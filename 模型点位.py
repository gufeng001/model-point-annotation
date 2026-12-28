bl_info = {
    "name": "三维模型点位标注与修改",
    "category": "3D View",
    "blender": (4, 2, 0),
    "version": (0, 4, 0),
}

import json
import math
from dataclasses import dataclass
from pathlib import Path

import blf
import bmesh
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector


COLORS = {
    "拐角": (0.49, 0.88, 1, 1),
    "交界候选": (1, 0.69, 0.33, 1),
    "手动": (0.67, 1, 0.54, 1),
    "孔心": (0.92, 0.65, 1, 1),
    "孔缘": (0.83, 0.57, 1, 1),
    "圆心": (0.92, 0.65, 1, 1),
    "圆缘": (0.83, 0.57, 1, 1),
}
DRAW_HANDLE = None
EDIT_PREVIEWS = {}


def load_points(scene):
    return json.loads(scene.get("点位记录", "[]"))


def save_points(scene, points):
    scene["点位记录"] = json.dumps(points, ensure_ascii=False)


def visible_points(scene, points=None):
    if points is None:
        points = load_points(scene)
    automatic = sorted((p for p in points if p["kind"] != "手动"),
                       key=lambda p: (p["kind"] not in {"孔心", "圆心"}, p["rank"]))
    minimum = min(len(automatic), 8 + sum(p["kind"] in {"孔心", "圆心"} for p in automatic))
    count = minimum + (len(automatic) - minimum) * scene.annotation_density // 100
    return automatic[:count] + [p for p in points if p["kind"] == "手动"]


def scale_to_mm(scene):
    return 1000 * scene.unit_settings.scale_length if scene.unit_settings.system != "NONE" else None


def world_position(scene, point):
    obj = scene.objects.get(point["object"])
    return obj.matrix_world @ Vector(point["local"]) if obj else None


def measurement(scene, points=None):
    if points is None:
        points = load_points(scene)
    by_number = {point["number"]: point for point in points}
    numbers = (scene.annotation_first, scene.annotation_second)
    if not all(number in by_number for number in numbers):
        return None
    start, end = (world_position(scene, by_number[number]) for number in numbers)
    if start is None or end is None:
        return None
    factor = scale_to_mm(scene)
    distance = (end - start).length * (factor or 1)
    return distance, "毫米" if factor else "场景单位"


def find_candidates(obj):
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        mesh.normal_update()
        threshold = math.radians(28)
        bends = {edge: edge.calc_face_angle_signed() for edge in mesh.edges if edge.is_manifold}
        candidates = []
        for vertex in mesh.verts:
            sharp = [edge for edge in vertex.link_edges if abs(bends.get(edge, 0)) >= threshold]
            if len(sharp) < 2:
                continue
            directions = [(edge.other_vert(vertex).co - vertex.co).normalized() for edge in sharp]
            if all(abs(directions[0].dot(direction)) > 0.94 for direction in directions[1:]):
                continue
            kind = "交界候选" if any(bends[edge] < -threshold for edge in sharp) else "拐角"
            candidates.append((vertex.co.copy(), kind, sum(abs(bends[edge]) for edge in sharp)))
        return sorted(candidates, key=lambda item: (-item[2], tuple(item[0])))
    finally:
        mesh.free()


def rank_candidates(obj, candidates):
    if not candidates:
        return []
    # 按模型范围铺开显示，先覆盖主要结构，再补近邻。
    positions = [obj.matrix_world @ candidate[0] for candidate in candidates]
    radius = max(obj.dimensions) * 0.026
    nearest = [float("inf")] * len(candidates)
    available = set(range(len(candidates)))
    result = []
    while available and len(result) < 96:
        chosen = max(available, key=lambda i: (nearest[i], -i))
        if nearest[chosen] < radius * radius:
            break
        result.append(candidates[chosen][:2])
        available.remove(chosen)
        for index in available:
            distance = (positions[index] - positions[chosen]).length_squared
            nearest[index] = min(nearest[index], distance)
    return result


def fit_round_loop(loop, normal):
    loop = sorted(loop, key=tuple)
    origin = sum(loop, Vector()) / len(loop)
    u = (loop[0] - origin).normalized()
    v = normal.cross(u).normalized()
    coordinates = [((p - origin).dot(u), (p - origin).dot(v)) for p in loop]
    equations = [Vector((2 * x, 2 * y, 1)) for x, y in coordinates]
    matrix = Matrix([[sum(row[i] * row[j] for row in equations) for j in range(3)] for i in range(3)])
    rhs = Vector([sum(row[i] * (x * x + y * y) for row, (x, y) in zip(equations, coordinates))
                  for i in range(3)])
    try:
        cx, cy, _ = matrix.inverted() @ rhs
    except ValueError:
        return None
    distances = [math.hypot(x - cx, y - cy) for x, y in coordinates]
    radius = sum(distances) / len(distances)
    if radius <= 1e-6 or max(abs(d - radius) for d in distances) > 0.012 * radius:
        return None
    angles = sorted(math.atan2(y - cy, x - cx) for x, y in coordinates)
    if max(b - a for a, b in zip(angles, angles[1:] + [angles[0] + math.tau])) > math.pi / 2:
        return None
    return origin + u * cx + v * cy, radius


def planar_boundaries(mesh, tolerance):
    unseen = set(mesh.faces)
    while unseen:
        seed = unseen.pop()
        normal = seed.normal
        origin = seed.verts[0].co
        faces = {seed}
        pending = [seed]
        while pending:
            face = pending.pop()
            for edge in face.edges:
                for neighbor in edge.link_faces:
                    if (neighbor in unseen and normal.dot(neighbor.normal) > 0.99999
                            and all(abs((vert.co - origin).dot(normal)) <= tolerance for vert in neighbor.verts)):
                        unseen.remove(neighbor)
                        faces.add(neighbor)
                        pending.append(neighbor)
        edges = {}
        for face in faces:
            for segment in face.loops:
                if sum(other in faces for other in segment.edge.link_faces) == 1:
                    edges.setdefault(segment.vert, []).append(segment.link_loop_next.vert)
        pending_edges = set(edges)
        while pending_edges:
            start = pending_edges.pop()
            loop = [start]
            cursor = start
            while len(edges.get(cursor, ())) == 1:
                cursor = edges[cursor][0]
                if cursor == start:
                    if len(loop) >= 8:
                        yield [vertex.co.copy() for vertex in loop], normal
                    break
                if cursor not in pending_edges:
                    break
                pending_edges.remove(cursor)
                loop.append(cursor)


def round_candidates(obj):
    mesh = bmesh.new()
    circles = []
    try:
        mesh.from_mesh(obj.data)
        mesh.normal_update()
        size = max((abs(component) for vert in mesh.verts for component in vert.co), default=0)
        for loop, normal in planar_boundaries(mesh, max(1e-6, size * 1e-5)):
            fit = fit_round_loop(loop, normal)
            if not fit:
                continue
            center, radius = fit
            signed_area = sum((a - center).cross(b - center).dot(normal)
                              for a, b in zip(loop, loop[1:] + loop[:1]))
            kind = "孔" if signed_area < 0 else "圆"
            perpendicular = min((Vector(axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
                                key=lambda axis: round(abs(axis.dot(normal)), 5))
            u = (perpendicular - perpendicular.dot(normal) * normal).normalized()
            v = normal.cross(u).normalized()
            rim = [max(loop, key=lambda p: (round((p - center).dot(axis), 6), tuple(p)))
                   for axis in (u, v, -u, -v)]
            circles.append((center, kind, rim))
        unique = {}
        for center, kind, rim in sorted(circles, key=lambda circle: circle[1] != "孔"):
            unique.setdefault(tuple(round(value, 4) for value in center), (center, kind, rim))
        circles = [unique[key] for key in sorted(unique)]
        return ([(center, kind + "心") for center, kind, _ in circles],
                [(point, kind + "缘") for _, kind, rim in circles for point in rim])
    finally:
        mesh.free()


def new_point(scene, obj, local, kind, rank=0):
    number = scene.get("点位序号", 0) + 1
    scene["点位序号"] = number
    return {"number": number, "object": obj.name, "local": list(local), "kind": kind, "rank": rank}


def anchor(point):
    return point["object"], tuple(round(value, 5) for value in point["local"])


class Scan(bpy.types.Operator):
    bl_idname = "point_annotation.scan"
    bl_label = "识别当前零件"
    bl_description = "从选中网格的明显折边识别拐角和交界候选"
    bl_options = {"UNDO"}

    def execute(self, context):
        scene, obj = context.scene, context.object
        if not obj or obj.type != "MESH" or obj.mode != "OBJECT":
            self.report({"WARNING"}, "请在物体模式选中一个网格零件")
            return {"CANCELLED"}
        points = load_points(scene)
        previous = {anchor(p): p for p in points if p["object"] == obj.name and p["kind"] != "手动"}
        removed = {(name, tuple(co)) for name, co in json.loads(scene.get("已移除锚点", "[]"))}
        centers, rims = round_candidates(obj)
        candidates = rank_candidates(obj, find_candidates(obj)) + centers + rims
        updated = []
        seen = set()
        for rank, (local, kind) in enumerate(candidates):
            key = obj.name, tuple(round(value, 5) for value in local)
            if key in removed or key in seen:
                continue
            seen.add(key)
            point = previous.pop(key, None)
            if point is None:
                point = new_point(scene, obj, local, kind)
            updated.append(dict(point, kind=kind, rank=rank))
        kept = [p for p in points if p["object"] != obj.name or p["kind"] == "手动"]
        save_points(scene, kept + updated)
        self.report({"INFO"}, f"识别到 {len(updated)} 个自动点位")
        return {"FINISHED"}


class Add(bpy.types.Operator):
    bl_idname = "point_annotation.add"
    bl_label = "在三维游标处添加"
    bl_description = "在三维游标指向的位置添加一个手动点"
    bl_options = {"UNDO"}

    def execute(self, context):
        scene, obj = context.scene, context.object
        if not obj or obj.type != "MESH" or obj.mode != "OBJECT":
            self.report({"WARNING"}, "请在物体模式选中一个网格零件")
            return {"CANCELLED"}
        point = new_point(scene, obj, obj.matrix_world.inverted_safe() @ scene.cursor.location, "手动")
        save_points(scene, load_points(scene) + [point])
        scene.annotation_point_number = point["number"]
        return {"FINISHED"}


class Remove(bpy.types.Operator):
    bl_idname = "point_annotation.remove"
    bl_label = "删除此编号的标注"
    bl_description = "移除输入编号对应的点位标注"
    bl_options = {"UNDO"}

    def execute(self, context):
        scene = context.scene
        points = load_points(scene)
        number = scene.annotation_point_number
        point = next((p for p in points if p["number"] == number), None)
        if point is None:
            self.report({"WARNING"}, "找不到这个编号")
            return {"CANCELLED"}
        if point["kind"] != "手动":
            removed = json.loads(scene.get("已移除锚点", "[]"))
            removed.append(anchor(point))
            scene["已移除锚点"] = json.dumps(removed, ensure_ascii=False)
        save_points(scene, [p for p in points if p["number"] != number])
        return {"FINISHED"}


def circumcenter(a, b, c):
    u, v = b - a, c - a
    normal = u.cross(v)
    if normal.length_squared <= 1e-10 * u.length_squared * v.length_squared:
        raise ValueError("三个点过于接近一条直线，请在弧上选择分得更开的三个点")
    return a + (v.cross(normal) * u.length_squared + normal.cross(u) * v.length_squared) / (
        2 * normal.length_squared
    )


class MarkArc(bpy.types.Operator):
    bl_idname = "point_annotation.mark_arc"
    bl_label = "用三个点标出圆心"
    bl_description = "沿同一圆弧取三个已编号的点，用它们计算圆心"
    bl_options = {"UNDO"}

    a: bpy.props.IntProperty(name="弧上第一个编号", min=1, default=1)
    b: bpy.props.IntProperty(name="弧上第二个编号", min=1, default=2)
    c: bpy.props.IntProperty(name="弧上第三个编号", min=1, default=3)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        scene = context.scene
        points = load_points(scene)
        by_number = {p["number"]: p for p in points}
        inputs = [by_number.get(number) for number in (self.a, self.b, self.c)]
        obj = context.object
        if not obj or obj.type != "MESH" or any(not p or p["object"] != obj.name for p in inputs):
            self.report({"WARNING"}, "三个编号须属于当前选中的同一个零件")
            return {"CANCELLED"}
        try:
            center = circumcenter(*(world_position(scene, point) for point in inputs))
            local = obj.matrix_world.inverted() @ center
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        point = new_point(scene, obj, local, "手动")
        point["feature"] = "三点定圆中心"
        save_points(scene, points + [point])
        scene.annotation_point_number = point["number"]
        self.report({"INFO"}, f"已添加 {point['number']} 号圆心")
        return {"FINISHED"}


class Export(bpy.types.Operator):
    bl_idname = "point_annotation.export"
    bl_label = "导出点位表"
    bl_description = "将当前点位表导出到模型文件旁"

    def execute(self, context):
        if not bpy.data.filepath:
            self.report({"WARNING"}, "请先保存模型")
            return {"CANCELLED"}
        scene = context.scene
        to_mm = scale_to_mm(scene)
        document = {"模型": Path(bpy.data.filepath).name, "单位": "毫米" if to_mm else "场景单位", "点位": []}
        for point in load_points(scene):
            position = world_position(scene, point)
            world = list(position * (to_mm or 1)) if position is not None else None
            record = {
                "编号": point["number"], "零件": point["object"], "类型": point["kind"],
                "零件局部坐标": point["local"], "场景坐标": world,
            }
            if point.get("feature"):
                record["说明"] = point["feature"]
            document["点位"].append(record)
        path = Path(bpy.data.filepath).with_suffix(".点位.json")
        try:
            path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"已导出 {path.name}")
        return {"FINISHED"}


def overlaps(first, second):
    return (first[0] < second[2] and first[2] > second[0]
            and first[1] < second[3] and first[3] > second[1])


def place_labels(anchors, width, height):
    placed = []
    directions = ((1, 0), (0, 1), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
    offsets = [(5, 3)] + [
        (5 + dx * radius, 3 + dy * radius)
        for radius in range(14, 155, 14) for dx, dy in directions
    ]
    occupied = [(x - 3, y - 3, x + 4, y + 4) for _, x, y in anchors]
    blf.size(0, 17)
    for point, x, y in anchors:
        label = str(point["number"])
        text_width, _ = blf.dimensions(0, label)
        rectangle = None
        for dx, dy in offsets:
            left, bottom = x + dx, y + dy
            box = (left - 2, bottom - 2, left + text_width + 3, bottom + 16)
            if (box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height
                    or any(overlaps(box, used) for used in occupied)):
                continue
            rectangle = box
            occupied.append(box)
            break
        placed.append((point, x, y, rectangle))
    return placed


def screen_labels(context, region, region_data):
    scene = context.scene
    if not scene.annotation_enabled or not region_data:
        return []
    sidebar = next((r for r in context.area.regions if r.type == "UI" and r.width > 1), None)
    width = min(region.width, sidebar.x - region.x - 5) if sidebar and sidebar.x > region.x else region.width
    anchors = []
    for point in visible_points(scene):
        obj = scene.objects.get(point["object"])
        if obj is None or not obj.visible_get(viewport=context.space_data):
            continue
        coords = location_3d_to_region_2d(region, region_data, obj.matrix_world @ Vector(point["local"]))
        if coords is not None and 5 < coords.x < width - 5 and 5 < coords.y < region.height - 5:
            anchors.append((point, coords.x, coords.y))
    return place_labels(anchors, width, region.height)


def hit_number(labels, x, y):
    for point, _, _, box in labels:
        if box and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            return point["number"]
    hits = [((px - x) ** 2 + (py - y) ** 2, point["number"]) for point, px, py, _ in labels]
    distance, number = min(hits, default=(float("inf"), 0))
    return number if distance <= 9 ** 2 else 0


def draw_lines(coordinates, color):
    if coordinates:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("color", color)
        batch_for_shader(shader, "LINES", {"pos": coordinates}).draw(shader)


def draw_points():
    context = bpy.context
    scene = context.scene
    preview = EDIT_PREVIEWS.get(scene.as_pointer())
    if preview and preview.obj == context.object and context.region_data:
        draw_edit_preview(context, preview)
    labels = screen_labels(context, context.region, context.region_data)
    if not labels:
        return
    selected = {scene.annotation_first, scene.annotation_second}
    endpoints = [(x, y) for p, x, y, _ in labels if p["number"] in selected]
    guides = []
    for _, x, y, box in labels:
        if box:
            guides.extend(((x, y), (box[0] + 2, box[1] + 6)))
    draw_lines(guides, (0.73, 0.76, 0.82, 1))
    if len(endpoints) == 2:
        draw_lines(endpoints, (1, 0.92, 0.45, 1))
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 5, 0, 0, 0, 1)
    blf.shadow_offset(0, 1, -1)
    for point, x, y, box in labels:
        color = (1, 0.97, 0.55, 1) if point["number"] in selected else COLORS[point["kind"]]
        blf.color(0, *color)
        blf.position(0, x - 3, y - 5, 0)
        blf.draw(0, "•")
        if box:
            blf.position(0, box[0] + 2, box[1] + 2, 0)
            blf.draw(0, str(point["number"]))
    blf.disable(0, blf.SHADOW)


class PickPair(bpy.types.Operator):
    bl_idname = "point_annotation.pick_pair"
    bl_label = "鼠标选两点"
    bl_description = "依次点击两个编号或圆点测距，按退出键取消"

    def invoke(self, context, event):
        if not context.scene.annotation_enabled or not visible_points(context.scene):
            self.report({"WARNING"}, "请先显示可选的点位")
            return {"CANCELLED"}
        self.previous = (context.scene.annotation_first, context.scene.annotation_second)
        context.scene.annotation_first = context.scene.annotation_second = 0
        context.scene.annotation_picking = True
        context.area.tag_redraw()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def finish(self, context):
        context.scene.annotation_picking = False
        context.area.tag_redraw()

    def modal(self, context, event):
        scene = context.scene
        if event.type == "ESC":
            scene.annotation_first, scene.annotation_second = self.previous
            self.finish(context)
            return {"CANCELLED"}
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"PASS_THROUGH"}
        region = next((r for r in context.area.regions if r.type == "WINDOW"), None)
        if region is None:
            return {"PASS_THROUGH"}
        x, y = event.mouse_x - region.x, event.mouse_y - region.y
        if not (0 <= x < region.width and 0 <= y < region.height):
            return {"PASS_THROUGH"}
        with context.temp_override(region=region):
            labels = screen_labels(context, region, context.region_data)
        number = hit_number(labels, x, y)
        if not number or number == scene.annotation_first:
            return {"PASS_THROUGH"}
        if not scene.annotation_first:
            scene.annotation_first = number
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        scene.annotation_second = number
        self.finish(context)
        return {"FINISHED"}


@dataclass
class EditPreview:
    obj: object
    mesh: object
    matrix: object
    original: tuple
    changed: dict
    edges: tuple
    old_points: list
    new_points: list
    before: float
    after: float
    unit: str


def clear_edit(scene, context):
    EDIT_PREVIEWS.pop(scene.as_pointer(), None)
    if context and context.area:
        context.area.tag_redraw()


def make_edit_preview(scene, obj):
    if not obj or obj.type != "MESH" or obj.mode != "OBJECT":
        raise ValueError("请在物体模式选中要修改的网格零件")
    mesh = obj.data
    if obj.library or mesh.library:
        raise ValueError("请先将外部链接零件复制成本地零件")
    if mesh.shape_keys or any(modifier.show_viewport for modifier in obj.modifiers):
        raise ValueError("该零件带有形态键或启用的修改器，请先用建模流程处理")
    matrix = obj.matrix_world.copy()
    if abs(matrix.determinant()) < 1e-12:
        raise ValueError("零件有轴被缩放到零，无法计算坐标")
    inverse = matrix.inverted()
    original = tuple(tuple(vertex.co) for vertex in mesh.vertices)
    whole = scene.annotation_scope == "WHOLE"
    selected = {vertex.index for vertex in mesh.vertices if whole or vertex.select}
    if not selected:
        raise ValueError("请先在编辑模式选定要改的顶点，再返回物体模式")
    by_position = {}
    for index, position in enumerate(original):
        by_position.setdefault(tuple(round(value, 5) for value in position), []).append(index)
    points = load_points(scene)
    by_number = {p["number"]: p for p in points}
    mode = scene.annotation_edit
    value = scene.annotation_value
    factor = scale_to_mm(scene)
    unit = "毫米" if factor else "场景单位"
    length_factor = factor or 1

    def resolve(number, required_state=None):
        point = by_number.get(number)
        if point is None:
            raise ValueError(f"找不到 {number} 号点")
        position = world_position(scene, point)
        if position is None:
            raise ValueError(f"{number} 号点的零件已无法定位")
        if required_state is not None:
            indices = by_position.get(anchor(point)[1], []) if point["object"] == obj.name else []
            if required_state == "MOVE" and (not indices or not all(i in selected for i in indices)):
                raise ValueError(f"{number} 号移动点须对应所选零件上已选中的实际顶点")
            if required_state == "FIX" and point["object"] == obj.name and (
                    whole or any(i in selected for i in indices)):
                raise ValueError(f"{number} 号固定点已在选区内，请将它移出选区")
        return position

    if mode == "MOVE":
        axis = Vector(tuple(float(axis == scene.annotation_axis) for axis in "XYZ"))
        delta = axis * (value / length_factor)
        transform = lambda position: position + delta
        before, after = 0, value
    else:
        fixed = resolve(scene.annotation_fixed, None if whole else "FIX")
        moving = resolve(scene.annotation_moving, "MOVE")
        direction = moving - fixed
        length = direction.length
        if length <= 1e-8:
            raise ValueError("固定点与移动点需要位于不同位置")
        if whole and by_number[scene.annotation_fixed]["object"] != obj.name:
            raise ValueError("整件调整的固定点须在当前零件上")
        before = length * length_factor
        if mode == "ANGLE":
            if whole:
                raise ValueError("改角度时请选择要转动的局部顶点")
            center = resolve(scene.annotation_reference_a, "FIX")
            first_arm, second_arm = fixed - center, moving - center
            axis = first_arm.cross(second_arm)
            if axis.length <= 1e-8 or not 0 < value < 180:
                raise ValueError("三个点须能形成角度，目标角度须介于零度和一百八十度之间")
            before = math.degrees(first_arm.angle(second_arm))
            turn = Quaternion(axis.normalized(), math.radians(value - before))
            transform = lambda position: center + turn @ (position - center)
            after, unit = value, "度"
        elif mode == "SCALE":
            if not whole or value <= 0:
                raise ValueError("整体缩放请选择整件范围，并输入大于零的百分比")
            ratio = value / 100
            transform = lambda position: fixed + (position - fixed) * ratio
            after = before * ratio
        else:
            if mode == "RATIO":
                reference_a = resolve(scene.annotation_reference_a, "FIX")
                reference_b = resolve(scene.annotation_reference_b, "FIX")
                after = (reference_b - reference_a).length * length_factor * value
            else:
                after = value
            if after <= 0:
                raise ValueError("目标距离须大于零")
            direction.normalize()
            if whole:
                ratio_delta = after / before - 1
                transform = lambda position: position + direction * ((position - fixed).dot(direction) * ratio_delta)
            else:
                delta = direction * ((after - before) / length_factor)
                transform = lambda position: position + delta

    changed = {}
    for index in selected:
        previous = Vector(original[index])
        position = inverse @ transform(matrix @ previous)
        if not all(math.isfinite(value) for value in position):
            raise ValueError("修改结果超出坐标范围")
        if (position - previous).length > 1e-7:
            changed[index] = position
    if not changed:
        raise ValueError("当前设置没有产生可预览的位移")
    new_points = []
    for point in points:
        if point["object"] != obj.name:
            new_points.append(point)
            continue
        indices = by_position.get(anchor(point)[1], [])
        if whole or (indices and all(index in selected for index in indices)):
            adjusted = inverse @ transform(matrix @ Vector(point["local"]))
            point = dict(point, local=list(adjusted))
        new_points.append(point)

    if mode != "MOVE":
        updated = {p["number"]: p for p in new_points}
        first = world_position(scene, updated[scene.annotation_fixed])
        second = world_position(scene, updated[scene.annotation_moving])
        if mode == "ANGLE":
            center = world_position(scene, updated[scene.annotation_reference_a])
            verified = math.degrees((first - center).angle(second - center))
        else:
            verified = (second - first).length * length_factor
        if not math.isclose(verified, after, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError("按当前选区计算出的尺寸与目标不一致，请调整固定点或选区")
        after = verified

    edges = tuple(tuple(edge.vertices) for edge in mesh.edges if any(i in changed for i in edge.vertices))
    return EditPreview(obj, mesh, matrix, original, changed, edges, points, new_points, before, after, unit)


def draw_edit_preview(context, preview):
    def projected(coordinates):
        return location_3d_to_region_2d(context.region, context.region_data, preview.matrix @ Vector(coordinates))

    indices = {index for edge in preview.edges for index in edge}
    old = {index: projected(preview.original[index]) for index in indices}
    new = {index: projected(preview.changed.get(index, preview.original[index])) for index in indices}
    for positions, color in ((old, (0.39, 0.43, 0.48, 1)), (new, (0.38, 0.92, 0.66, 1))):
        lines = [positions[index] for edge in preview.edges if all(positions[i] is not None for i in edge)
                 for index in edge]
        draw_lines(lines, color)


class PreviewEdit(bpy.types.Operator):
    bl_idname = "point_annotation.preview_edit"
    bl_label = "预览点位修改"

    def execute(self, context):
        scene = context.scene
        clear_edit(scene, context)
        try:
            preview = make_edit_preview(scene, context.object)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        EDIT_PREVIEWS[scene.as_pointer()] = preview
        return {"FINISHED"}


class CancelEdit(bpy.types.Operator):
    bl_idname = "point_annotation.cancel_edit"
    bl_label = "取消预览"

    def execute(self, context):
        clear_edit(context.scene, context)
        return {"FINISHED"}


class ApplyEdit(bpy.types.Operator):
    bl_idname = "point_annotation.apply_edit"
    bl_label = "应用预览"
    bl_description = "将预览写入当前零件，保留编号并更新锚点"
    bl_options = {"UNDO"}

    def execute(self, context):
        scene = context.scene
        preview = EDIT_PREVIEWS.get(scene.as_pointer())
        if not preview:
            self.report({"WARNING"}, "请先生成预览")
            return {"CANCELLED"}
        try:
            fresh = make_edit_preview(scene, context.object)
        except ValueError as error:
            clear_edit(scene, context)
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        if fresh != preview:
            clear_edit(scene, context)
            self.report({"WARNING"}, "模型或选区已有变化，请重新预览")
            return {"CANCELLED"}
        obj = context.object
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        for index, position in preview.changed.items():
            obj.data.vertices[index].co = position
        obj.data.update()
        save_points(scene, preview.new_points)
        clear_edit(scene, context)
        self.report({"INFO"}, f"已应用 · {preview.before:.2f} → {preview.after:.2f} {preview.unit}")
        return {"FINISHED"}


class UseMeasurement(bpy.types.Operator):
    bl_idname = "point_annotation.use_measurement"
    bl_label = "使用测距的两个编号"

    def execute(self, context):
        scene = context.scene
        if measurement(scene) is None:
            return {"CANCELLED"}
        scene.annotation_fixed = scene.annotation_first
        scene.annotation_moving = scene.annotation_second
        return {"FINISHED"}


class EditPanel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_model_point_edit"
    bl_label = "按编号修改模型"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "点位"

    def draw(self, context):
        scene, layout = context.scene, self.layout
        mode = scene.annotation_edit
        layout.prop(scene, "annotation_edit")
        layout.prop(scene, "annotation_scope")
        if mode == "MOVE":
            layout.prop(scene, "annotation_axis", expand=True)
        else:
            row = layout.row()
            row.enabled = measurement(scene) is not None
            row.operator(UseMeasurement.bl_idname)
            layout.prop(scene, "annotation_fixed")
            layout.prop(scene, "annotation_moving")
        if mode == "RATIO":
            layout.prop(scene, "annotation_reference_a", text="参考起点编号")
            layout.prop(scene, "annotation_reference_b", text="参考终点编号")
        elif mode == "ANGLE":
            layout.prop(scene, "annotation_reference_a", text="角度顶点编号")
        unit = "毫米" if scale_to_mm(scene) else "场景单位"
        value_label = {
            "DISTANCE": f"目标距离（{unit}）", "MOVE": f"位移（{unit}）",
            "SCALE": "缩放百分比", "ANGLE": "目标角度（度）", "RATIO": "目标距离 ÷ 参考距离",
        }
        layout.prop(scene, "annotation_value", text=value_label[mode])
        layout.operator(PreviewEdit.bl_idname)
        preview = EDIT_PREVIEWS.get(scene.as_pointer())
        if preview:
            layout.label(text=f"{preview.before:.2f} → {preview.after:.2f} {preview.unit}")
            layout.label(text=f"影响 {len(preview.changed)} 个顶点 · 绿色预览")
            row = layout.row(align=True)
            row.operator(ApplyEdit.bl_idname)
            row.operator(CancelEdit.bl_idname)


class PointPanel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_model_point_annotation"
    bl_label = "模型点位标注"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "点位"

    def draw(self, context):
        scene, layout = context.scene, self.layout
        points = load_points(scene)
        layout.prop(scene, "annotation_enabled")
        layout.prop(scene, "annotation_density", slider=True)
        layout.label(text=f"当前档位 {len(visible_points(scene, points))} 点 · 共 {len(points)} 点")
        layout.label(text="蓝色拐角 · 橙色交界候选")
        layout.label(text="紫色圆孔和圆边 · 绿色手动点")
        layout.separator()
        row = layout.row()
        row.enabled = not scene.annotation_picking
        row.operator(PickPair.bl_idname)
        if scene.annotation_picking:
            layout.label(text="请点击第二个点" if scene.annotation_first else "请点击第一个点")
        elif (result := measurement(scene, points)) is not None:
            layout.label(text=f"{scene.annotation_first} 号到 {scene.annotation_second} 号")
            layout.label(text=f"直线距离 {result[0]:.2f} {result[1]}")
        layout.separator()
        layout.operator(Scan.bl_idname)
        layout.operator(Add.bl_idname)
        layout.operator(MarkArc.bl_idname)
        layout.prop(scene, "annotation_point_number")
        layout.operator(Remove.bl_idname)
        layout.separator()
        layout.operator(Export.bl_idname)


CLASSES = (Scan, Add, Remove, MarkArc, Export, PickPair, PreviewEdit, CancelEdit, ApplyEdit,
           UseMeasurement, PointPanel, EditPanel)

EDIT_PROPERTIES = {
    "annotation_edit": bpy.props.EnumProperty(
        name="修改方式", update=clear_edit, default="DISTANCE", items=(
            ("DISTANCE", "两点距离", "调整固定点和移动点的距离"),
            ("SCALE", "整体缩放", "以固定点为中心按百分比等比缩放"),
            ("RATIO", "距离比例", "以另一组点的距离乘指定比例作为目标"),
            ("ANGLE", "调整角度", "绕角度顶点旋转选定顶点"),
            ("MOVE", "沿轴移动", "沿场景坐标轴移动指定范围"),
        )
    ),
    "annotation_scope": bpy.props.EnumProperty(
        name="影响范围", update=clear_edit, default="WHOLE", items=(
            ("WHOLE", "整个零件", "作用于当前零件的全部网格顶点"),
            ("SELECTED", "已选顶点", "作用于上一次在编辑模式选中的顶点"),
        )
    ),
    "annotation_fixed": bpy.props.IntProperty(name="固定点编号", min=1, default=1, update=clear_edit),
    "annotation_moving": bpy.props.IntProperty(name="移动点编号", min=1, default=2, update=clear_edit),
    "annotation_reference_a": bpy.props.IntProperty(min=1, default=3, update=clear_edit),
    "annotation_reference_b": bpy.props.IntProperty(min=1, default=4, update=clear_edit),
    "annotation_value": bpy.props.FloatProperty(name="目标值", default=100, precision=3, update=clear_edit),
    "annotation_axis": bpy.props.EnumProperty(name="移动轴", update=clear_edit, items=(
        ("X", "左右", "场景横轴"), ("Y", "前后", "场景纵轴"), ("Z", "上下", "场景竖轴"),
    )),
}


@bpy.app.handlers.persistent
def clear_previews_on_load(*_):
    EDIT_PREVIEWS.clear()


def register():
    global DRAW_HANDLE
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.annotation_enabled = bpy.props.BoolProperty(name="显示点位", default=True)
    bpy.types.Scene.annotation_density = bpy.props.IntProperty(name="标注密度", min=0, max=100, default=25, subtype="PERCENTAGE")
    bpy.types.Scene.annotation_point_number = bpy.props.IntProperty(name="点位编号", min=1, default=1)
    bpy.types.Scene.annotation_first = bpy.props.IntProperty(min=0, options={"SKIP_SAVE"})
    bpy.types.Scene.annotation_second = bpy.props.IntProperty(min=0, options={"SKIP_SAVE"})
    bpy.types.Scene.annotation_picking = bpy.props.BoolProperty(options={"SKIP_SAVE"})
    for name, prop in EDIT_PROPERTIES.items():
        setattr(bpy.types.Scene, name, prop)
    bpy.app.handlers.load_pre.append(clear_previews_on_load)
    DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(draw_points, (), "WINDOW", "POST_PIXEL")


def unregister():
    global DRAW_HANDLE
    bpy.types.SpaceView3D.draw_handler_remove(DRAW_HANDLE, "WINDOW")
    DRAW_HANDLE = None
    bpy.app.handlers.load_pre.remove(clear_previews_on_load)
    EDIT_PREVIEWS.clear()
    for name in ("annotation_enabled", "annotation_density", "annotation_point_number",
                 "annotation_first", "annotation_second", "annotation_picking"):
        delattr(bpy.types.Scene, name)
    for name in EDIT_PROPERTIES:
        delattr(bpy.types.Scene, name)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


def show_demo_panel():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "UI"), None)
                if region is not None and hasattr(region, "active_panel_category"):
                    region.active_panel_category = "点位"
                area.tag_redraw()


if __name__ == "__main__":
    register()
    if not bpy.app.background:
        bpy.app.timers.register(show_demo_panel, first_interval=0.5)

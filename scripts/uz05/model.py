"""UZ-05 的 MuJoCo 模型封装：加载、索引、接触、地形、几何量测。"""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .spec import MESH_DIR, MODEL_XML

HIP_JOINTS = (
    "left_J_chassis_link2",
    "left_J_chassis_link4",
    "right_J_chassis_link2",
    "right_J_chassis_link4",
)
WHEEL_JOINTS = ("left_J_link6_wheel", "right_J_link6_wheel")
WHEEL_CONTACT_GEOMS = ("left_wheel_collision", "right_wheel_collision")
BODY_CONTACT_GEOMS = ("chassis_collision", "gimbal_collision")
HIP_SITES = ("left_hip_axis_limit_site", "right_hip_axis_limit_site")
WHEEL_SITES = ("left_wheel_axis_limit_site", "right_wheel_axis_limit_site")

CONTACT_FORCE_THRESHOLD = 1.0


def wheel_axis_metrics(centers, axes) -> dict[str, float]:
    """Perpendicular centre-to-opposite-axle distances; coincident lines give zero."""
    centers, axes = np.asarray(centers), np.asarray(axes)
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    delta = centers[1] - centers[0]
    return {
        'axle_line_offset_m': float(max(np.linalg.norm(np.cross(delta, axis)) for axis in axes)),
        'axle_parallel_error_deg': float(np.degrees(np.arccos(np.clip(abs(axes[0] @ axes[1]), 0, 1)))),
    }


def support_posture_metrics(com, wheel_centers, rotation, wheel_radius) -> dict[str, float]:
    """Compare chassis-up and support-to-COM lean in the sagittal vertical plane.

    The support reference is the wheel-centre midpoint lowered by wheel radius,
    a geometric proxy rather than a force centre or a commanded acceleration.
    """
    rotation = np.asarray(rotation)
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    heading = np.array([np.cos(yaw), np.sin(yaw), 0.])
    support = np.mean(wheel_centers, axis=0).copy()
    support[2] -= wheel_radius
    displacement = np.asarray(com) - support
    com_lean = float(np.arctan2(displacement @ heading, displacement[2]))
    chassis_lean = float(np.arctan2(rotation[:, 2] @ heading, rotation[2, 2]))
    error = chassis_lean - com_lean
    return {'support_com_lean_rad': com_lean, 'chassis_lean_rad': chassis_lean,
            'support_pitch_error_rad': float(np.arctan2(np.sin(error), np.cos(error)))}


@dataclass
class TerrainSpec:
    """地形描述。``flat`` = 平面；``stairs`` = 沿 +X 的阶梯。"""

    kind: str = "flat"
    step_height: float = 0.06
    step_depth: float = 0.30
    num_steps: int = 8
    start_x: float = 0.8
    width: float = 4.0
    friction: tuple[float, float, float] = (1.0, 0.01, 0.001)
    complex_level: int = 0
    layout: str = "random"


def _strip_visual_geoms(root: ET.Element) -> tuple[int, int]:
    """删掉纯显示用的 mesh geom 及其 mesh 资产，返回 (geom 数, mesh 数)。

    **为什么必须删**：``body_000..011.stl`` 每个 10 MB（≈20 万三角面），
    ``gimal_00X.obj`` 各 8 MB。MuJoCo 编译这些高模约需 **2 GB 内存/进程**，
    而 8 个 subproc 环境就是 16 GB —— 14 GB 的机器直接卡死（已实测）。
    它们 ``contype=0 conaffinity=0``、质量也走独立的 ``<inertial>``（已逐 body
    对比：删前删后 mass/inertia/ipos 完全一致），对物理零影响。
    需要渲染（回放/截图）时用 ``UZ05_VISUAL=1`` 保留。
    """
    worldbody = root.find("worldbody")
    removed_geoms = 0
    for parent in worldbody.iter():
        for geom in list(parent):
            if (
                geom.tag == "geom"
                and geom.get("type") == "mesh"
                and geom.get("contype") == "0"
                and geom.get("conaffinity") == "0"
            ):
                parent.remove(geom)
                removed_geoms += 1
    used = {g.get("mesh") for g in worldbody.iter("geom") if g.get("mesh")}
    removed_meshes = 0
    asset = root.find("asset")
    if asset is not None:
        for mesh in list(asset):
            # 只删有 file 的（贵）；内联 vertex/face 的网格留着，反正很小
            if (mesh.tag == "mesh" and mesh.get("file")
                    and mesh.get("name") not in used):
                asset.remove(mesh)
                removed_meshes += 1
    return removed_geoms, removed_meshes


def _build_xml(terrain: TerrainSpec, visual: bool = False) -> str:
    """把 meshdir 与地形注入基础 MJCF，返回临时文件路径。"""
    tree = ET.parse(MODEL_XML)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", str(MESH_DIR))
    compiler.set("angle", "radian")

    if not visual:
        _strip_visual_geoms(root)
    else:
        asset = root.find("asset")
        missing = [] if asset is None else [
            mesh.get("file") for mesh in asset.findall("mesh")
            if mesh.get("file") and not (MESH_DIR / mesh.get("file")).is_file()
        ]
        if missing:
            preview = ", ".join(missing[:3])
            more = " …" if len(missing) > 3 else ""
            raise FileNotFoundError(
                f"UZ05 visual mesh assets are missing under {MESH_DIR}: {preview}{more}. "
                "Set UZ05_MESH_DIR to the directory containing the MJCF mesh files."
            )

    # The source MJCF places its overview camera under the free-floating chassis.
    # That is useful for an attached robot camera, but wrong for an evaluation
    # replay: the camera follows pitch and makes the world appear to rotate while
    # hiding the robot's actual attitude. Relocate it in the temporary visual
    # model only; the source MJCF and all physics/training contracts stay intact.
    if visual and os.environ.get("UZ05_REPLAY_CAMERA") == "side":
        camera = None
        for parent in root.iter():
            for child in list(parent):
                if child.tag == "camera" and child.get("name") == "overview":
                    parent.remove(child)
                    camera = child
                    break
            if camera is not None:
                break
        if camera is None:
            camera = ET.Element("camera", name="overview")
        camera.set("pos", "0 -1.55 0.78")
        # Side-on to the pitch axis (+Y), with world Z kept vertical in frame.
        camera.set("xyaxes", "1 0 0 0 0.295 0.955")
        root.find("worldbody").append(camera)

    worldbody = root.find("worldbody")
    # The new standalone RL asset has its own floor. Terrain belongs to this
    # environment: replace source planes rather than create coplanar contacts.
    for geom in list(worldbody.findall("geom")):
        if geom.get("type") == "plane":
            worldbody.remove(geom)
    if visual and os.environ.get("UZ05_REPLAY_CAMERA") == "side":
        # World-fixed references make the fixed camera's pitch comparison obvious.
        ET.SubElement(
            worldbody, "geom", name="replay_floor_reference", type="box",
            pos="0 0 0.004", size="1.5 0.006 0.004",
            rgba="0.20 0.52 0.55 1", contype="0", conaffinity="0", mass="0",
        )
        ET.SubElement(
            worldbody, "geom", name="replay_vertical_reference", type="cylinder",
            pos="0.52 0.02 0.45", size="0.006 0.45",
            rgba="0.30 0.92 0.78 1", contype="0", conaffinity="0", mass="0",
        )
    friction = " ".join(str(v) for v in terrain.friction)
    ground = ET.SubElement(
        worldbody, "geom", name="ground", type="plane", size="20 20 0.1",
        friction=friction, rgba="0.30 0.33 0.36 1",
    )
    if os.environ.get("UZ05_REPLAY_SCENE") == "checker":
        # Replay-only render assets: no changes to collision, inertia or actuators.
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        ET.SubElement(asset, "texture", name="replay_sky", type="skybox", builtin="gradient",
                      rgb1="0.85 0.86 0.76", rgb2="0.98 0.95 0.80", width="512", height="3072")
        ET.SubElement(asset, "texture", name="replay_checker", type="2d", builtin="checker",
                      rgb1="0.10 0.11 0.12", rgb2="0.78 0.79 0.78", width="512", height="512")
        ET.SubElement(asset, "material", name="replay_floor", texture="replay_checker",
                      texrepeat="2 2", texuniform="true", reflectance="0.15", shininess="0.2")
        ground.set("material", "replay_floor")
        ground.set("rgba", "1 1 1 1")
        visual_settings = root.find("visual")
        if visual_settings is None:
            visual_settings = ET.SubElement(root, "visual")
        rgba = visual_settings.find("rgba")
        if rgba is None:
            rgba = ET.SubElement(visual_settings, "rgba")
        rgba.set("haze", "0.95 0.93 0.80 1")
        map_settings = visual_settings.find("map")
        if map_settings is None:
            map_settings = ET.SubElement(visual_settings, "map")
        map_settings.set("haze", "0.4")
    if terrain.kind in ("complex", "all"):
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        zscale = "0.60" if (terrain.complex_level >= 1 or terrain.layout in ("segmented", "all")) else "0.30"
        all_showcase = (terrain.kind == "all" and terrain.layout == "all")
        all_train = (terrain.kind == "all" and terrain.layout != "all")
        if all_showcase:
            ET.SubElement(
                asset, "hfield", name="terrain_hfield",
                nrow="201", ncol="801", size=f"40 10 {zscale} 0.05",
            )
            hfield_pos = "0 0 0"
        elif all_train:
            # Dual-arena training: 28m x 28m complex hfield centered at x=-18m
            # (x in [-32, -4]), keeping x >= 0 completely clear for 20cm x 6 stairs.
            ET.SubElement(
                asset, "hfield", name="terrain_hfield",
                nrow="201", ncol="201", size=f"14 14 {zscale} 0.05",
            )
            hfield_pos = "-18 0 0"
        elif terrain.layout == "segmented":
            ET.SubElement(
                asset, "hfield", name="terrain_hfield",
                nrow="161", ncol="481", size=f"24 8 {zscale} 0.05",
            )
            hfield_pos = "0 0 0"
        else:
            hgrid = "201" if terrain.complex_level >= 1 else "129"
            ET.SubElement(
                asset, "hfield", name="terrain_hfield",
                nrow=hgrid, ncol=hgrid, size=f"10 10 {zscale} 0.05",
            )
            hfield_pos = "0 0 0"
        hfield_attrs = dict(
            name="terrain_hfield", type="hfield",
            hfield="terrain_hfield", pos=hfield_pos,
            friction=friction, rgba="0.36 0.39 0.42 1",
        )
        if os.environ.get("UZ05_REPLAY_SCENE") == "checker":
            ET.SubElement(
                asset, "texture", name="replay_hfield_tex", type="2d", builtin="checker",
                rgb1="0.30 0.33 0.37", rgb2="0.46 0.49 0.53", width="512", height="512",
            )
            rep = "40 10" if all_showcase else ("14 14" if all_train else ("24 8" if terrain.layout == "segmented" else "10 10"))
            ET.SubElement(
                asset, "material", name="replay_hfield_mat", texture="replay_hfield_tex",
                texrepeat=rep, texuniform="false", reflectance="0.08", shininess="0.15",
            )
            hfield_attrs["material"] = "replay_hfield_mat"
            hfield_attrs["rgba"] = "1 1 1 1"
        ET.SubElement(worldbody, "geom", **hfield_attrs)
    if terrain.kind == "stairs" or (terrain.kind == "all" and terrain.layout != "all"):
        for index in range(terrain.num_steps):
            height = terrain.step_height * (index + 1)
            x0 = terrain.start_x + terrain.step_depth * index
            depth = (
                max(terrain.step_depth, 40.0)
                if (terrain.num_steps > 1 and index == terrain.num_steps - 1)
                else terrain.step_depth
            )
            ET.SubElement(
                worldbody, "geom", name=f"step_{index}", type="box",
                pos=f"{x0 + depth / 2:.5f} 0 {height / 2:.5f}",
                size=f"{depth / 2:.5f} {terrain.width / 2:.5f} {height / 2:.5f}",
                friction=friction, rgba="0.42 0.45 0.48 1",
            )
    if terrain.kind == "all" and terrain.layout == "all":
        # 20cm x 6-step up -> 3.0m top platform -> 6-step down stair bridge at x=[25.0, 31.3]
        n_up = max(1, int(terrain.num_steps))
        sh = float(terrain.step_height) if terrain.step_height > 0.0 else 0.20
        sd = float(terrain.step_depth) if terrain.step_depth > 0.0 else 0.30
        sw = max(float(terrain.width), 6.0)
        x_start = 25.0
        top_platform_extra = 3.0
        for index in range(n_up):
            height = sh * (index + 1)
            x0 = x_start + sd * index
            depth = (sd + top_platform_extra) if index == n_up - 1 else sd
            rgba = (
                "0.54 0.58 0.62 1" if index == n_up - 1
                else ("0.46 0.50 0.54 1" if index % 2 == 0 else "0.38 0.42 0.46 1")
            )
            ET.SubElement(
                worldbody, "geom", name=f"step_{index}", type="box",
                pos=f"{x0 + depth / 2:.5f} 0 {height / 2:.5f}",
                size=f"{depth / 2:.5f} {sw / 2:.5f} {height / 2:.5f}",
                friction=friction, rgba=rgba,
            )
        x_down_start = x_start + sd * n_up + top_platform_extra
        x_stairs_end = x_down_start + sd * (n_up - 1)
        for d_idx in range(n_up - 1):
            level = n_up - 1 - d_idx
            height = sh * level
            x0 = x_down_start + sd * d_idx
            rgba = "0.46 0.50 0.54 1" if level % 2 == 1 else "0.38 0.42 0.46 1"
            ET.SubElement(
                worldbody, "geom", name=f"step_down_{d_idx}", type="box",
                pos=f"{x0 + sd / 2:.5f} 0 {height / 2:.5f}",
                size=f"{sd / 2:.5f} {sw / 2:.5f} {height / 2:.5f}",
                friction=friction, rgba=rgba,
            )
        if os.environ.get("UZ05_REPLAY_SCENE") == "checker":
            # Non-colliding visual zone boundary posts along y = ±4.5 m
            zone_markers = (
                (1.5,  "0.95 0.55 0.15 1"),  # rough
                (5.0,  "0.20 0.72 0.85 1"),  # undulating
                (8.5,  "0.85 0.30 0.65 1"),  # asymmetric
                (12.5, "0.25 0.80 0.45 1"),  # side_slope
                (16.5, "0.95 0.80 0.15 1"),  # bumps_steps
                (20.0, "0.55 0.45 0.95 1"),  # ramp_crest
                (23.5, "0.75 0.78 0.82 1"),  # flat_approach
                (x_start, "0.92 0.25 0.25 1"),  # stairs_20cm_l6
                (x_stairs_end, "0.25 0.85 0.35 1"),  # flat_finish
            )
            for m_idx, (mx, mrgba) in enumerate(zone_markers):
                for side_name, my in (("L", 4.5), ("R", -4.5)):
                    ET.SubElement(
                        worldbody, "geom", name=f"zone_post_{m_idx}_{side_name}", type="cylinder",
                        pos=f"{mx:.2f} {my:.2f} 0.35", size="0.06 0.35",
                        rgba=mrgba, contype="0", conaffinity="0", mass="0",
                    )

    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=str(MODEL_XML.parent), delete=False
    )
    handle.write(ET.tostring(root, encoding="unicode"))
    handle.close()
    return handle.name


class UZ05Model:
    """模型 + 数据 + 索引 + 传感量的薄封装。"""

    def __init__(self, terrain: TerrainSpec | None = None, visual: bool | None = None):
        self.terrain = terrain or TerrainSpec()
        # 默认删掉高模显示网格（省 ~2GB/进程，见 _strip_visual_geoms）；
        # 要渲染时设 UZ05_VISUAL=1。
        if visual is None:
            visual = os.environ.get("UZ05_VISUAL", "0") not in ("0", "", "false", "False")
        self.visual = bool(visual)
        path = _build_xml(self.terrain, visual=self.visual)
        try:
            self.model = mujoco.MjModel.from_xml_path(path)
        finally:
            Path(path).unlink(missing_ok=True)
        self.data = mujoco.MjData(self.model)

        jid = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
        sid = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, n)
        gid = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        bid = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)

        self.hip_qpos_adr = [int(self.model.jnt_qposadr[jid(n)]) for n in HIP_JOINTS]
        self.hip_dof_adr = [int(self.model.jnt_dofadr[jid(n)]) for n in HIP_JOINTS]
        self.wheel_qpos_adr = [int(self.model.jnt_qposadr[jid(n)]) for n in WHEEL_JOINTS]
        self.wheel_dof_adr = [int(self.model.jnt_dofadr[jid(n)]) for n in WHEEL_JOINTS]
        self.wheel_joint_ids = [jid(n) for n in WHEEL_JOINTS]
        self.wheel_geoms = [gid(n) for n in WHEEL_CONTACT_GEOMS]
        self.body_geoms = [gid(n) for n in BODY_CONTACT_GEOMS]
        self.ground_geom = gid("ground")
        if self.terrain.kind == "all" and self.terrain.layout == "all":
            n_up = max(1, int(self.terrain.num_steps))
            self.step_geoms = (
                [gid(f"step_{i}") for i in range(n_up)]
                + [gid(f"step_down_{i}") for i in range(n_up - 1)]
            )
        elif self.terrain.kind in ("stairs", "all"):
            self.step_geoms = [gid(f"step_{i}") for i in range(self.terrain.num_steps)]
        else:
            self.step_geoms = []
        self.hfield_geom = gid("terrain_hfield") if self.terrain.kind in ("complex", "all") else -1
        self.hfield_id = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_HFIELD, "terrain_hfield")
            if self.terrain.kind in ("complex", "all") else -1
        )
        self.hfield_center_x = -18.0 if (self.terrain.kind == "all" and self.terrain.layout != "all") else 0.0
        if self.terrain.kind == "all" and self.terrain.layout == "all":
            self.hfield_half_x = 40.0
            self.hfield_half_y = 10.0
        elif self.terrain.kind == "all":
            self.hfield_half_x = 14.0
            self.hfield_half_y = 14.0
        elif self.terrain.kind == "complex" and self.terrain.layout == "segmented":
            self.hfield_half_x = 24.0
            self.hfield_half_y = 8.0
        else:
            self.hfield_half_x = 10.0
            self.hfield_half_y = 10.0
        self.hfield_half_extent = self.hfield_half_x
        self.hfield_z_scale = 0.60 if (self.terrain.complex_level >= 1 or self.terrain.layout in ("segmented", "all")) else 0.30
        self.terrain_kind_active = "flat"
        self._segmented_generated = False
        self.terrain_segments: list[tuple[float, float, str]] = []
        self.hip_sites = [sid(n) for n in HIP_SITES]
        self.wheel_sites = [sid(n) for n in WHEEL_SITES]
        self.chassis_body = bid("chassis")
        # Physical leg capsules, excluding meshes and the wheel cylinders.
        self.leg_capsules = tuple(np.array([
            i for i in range(self.model.ngeom)
            if self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE
            and self.model.geom_contype[i] != 0
            and (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith(f'{side}_link_')
        ], dtype=int) for side in ('left', 'right'))
        if any(len(ids) == 0 for ids in self.leg_capsules):
            raise ValueError('physical leg capsule geometry is missing')
        self.wheel_bodies = [
            int(self.model.jnt_bodyid[jid(n)]) for n in WHEEL_JOINTS
        ]
        # Read the selected plant so historical 55 mm models retain their geometry.
        radii = self.model.geom_size[self.wheel_geoms, 0]
        if not np.allclose(radii, radii[0], rtol=0, atol=1e-12):
            raise ValueError('left/right wheel collision radii must match')
        self.wheel_radius = float(radii[0])
        self._contact_force = np.zeros(6, dtype=np.float64)
        from .reset_projection import ClosedChainReset
        self.reset_projector = ClosedChainReset(self.model)
        aid = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.hip_actuator_ids = np.array([aid(n) for n in (
            'left_dm8009p_link2', 'left_dm8009p_link4',
            'right_dm8009p_link2', 'right_dm8009p_link4')])
        self.wheel_actuator_ids = np.array([aid(n) for n in (
            'left_rm3508_wheel', 'right_rm3508_wheel')])
        if np.any(np.r_[self.hip_actuator_ids, self.wheel_actuator_ids] < 0):
            raise ValueError('missing named UZ05 actuator')
        for ids, names in ((self.hip_actuator_ids, HIP_JOINTS),
                           (self.wheel_actuator_ids, WHEEL_JOINTS)):
            if any(self.model.actuator_trnid[a, 0] != jid(n) for a, n in zip(ids, names)):
                raise ValueError('UZ05 actuator-to-joint mapping mismatch')

    # ---------------------------------------------------------------- 状态
    def reset(self, height: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = float(height)
        mujoco.mj_forward(self.model, self.data)

    def forward(self) -> None:
        mujoco.mj_forward(self.model, self.data)

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)

    # ---------------------------------------------------------------- 几何
    @property
    def base_pos(self) -> np.ndarray:
        return self.data.qpos[:3]

    @property
    def base_quat(self) -> np.ndarray:
        """MuJoCo 顺序 (w, x, y, z)。"""
        return self.data.qpos[3:7]

    @property
    def base_lin_vel_world(self) -> np.ndarray:
        return self.data.qvel[:3]

    @property
    def base_ang_vel_world(self) -> np.ndarray:
        """Angular velocity expressed in world coordinates.

        MuJoCo stores the rotational part of a free-joint ``qvel`` in the
        free body's local frame.  Keep this property's world-frame contract
        explicit because callers commonly pass its result through
        :meth:`body_frame`.
        """
        world = np.empty(3, dtype=np.float64)
        mujoco.mju_rotVecQuat(world, self.data.qvel[3:6], self.data.qpos[3:7])
        return world

    def rotation_matrix(self) -> np.ndarray:
        """机体系 → 世界系的旋转矩阵。"""
        return self.data.xmat[self.chassis_body].reshape(3, 3)

    def body_frame(self, world_vector: np.ndarray) -> np.ndarray:
        return self.rotation_matrix().T @ np.asarray(world_vector, dtype=np.float64)

    def leg_lengths(self) -> np.ndarray:
        """左/右腿长（hip 站点 → 轮站点，tendon 口径）。"""
        return np.array(
            [
                np.linalg.norm(self.data.site_xpos[h] - self.data.site_xpos[w])
                for h, w in zip(self.hip_sites, self.wheel_sites)
            ],
            dtype=np.float64,
        )

    def wheel_stance(self) -> dict[str, float]:
        """Wheel centers relative to their hips in body coordinates (metres).

        Angle-independent: periodic joint rotations remain allowed. This detects
        an artificial diagonal support base even when the chassis is upright.
        """
        offsets = np.array([
            self.body_frame(self.data.site_xpos[w] - self.data.site_xpos[h])
            for h, w in zip(self.hip_sites, self.wheel_sites)
        ])
        return {
            "wheel_fore_aft_left_m": float(offsets[0, 0]),
            "wheel_fore_aft_right_m": float(offsets[1, 0]),
            "wheel_stagger_m": float(abs(offsets[0, 0] - offsets[1, 0])),
            "wheel_offset_max_m": float(np.max(np.abs(offsets[:, 0]))),
            "leg_drop_left_m": float(-offsets[0, 2]),
            "leg_drop_right_m": float(-offsets[1, 2]),
            "leg_drop_difference_m": float(offsets[1, 2] - offsets[0, 2]),
        }

    def joint_positions(self) -> np.ndarray:
        return np.asarray(self.data.qpos[self.hip_qpos_adr], dtype=np.float64)

    def wheel_axle_geometry(self) -> dict[str, float]:
        return wheel_axis_metrics(self.data.site_xpos[self.wheel_sites], self.data.xaxis[self.wheel_joint_ids])

    def wheel_support_lift_from_tilt(self) -> np.ndarray:
        """World vertical base-to-wheel distance minus its upright projection.

        At fixed leg geometry and wheel-center height, body-up gives the
        vertical distance the same pose would have with a level chassis.
        """
        wheel_to_base = self.base_pos - self.data.site_xpos[self.wheel_sites]
        return wheel_to_base[:, 2] - wheel_to_base @ self.rotation_matrix()[:, 2]

    def support_posture(self) -> dict[str, float]:
        return support_posture_metrics(self.data.subtree_com[self.chassis_body],
                                       self.data.site_xpos[self.wheel_sites], self.rotation_matrix(),
                                       self.wheel_radius)

    def leg_envelope(self) -> dict[str, float]:
        """Body-frame fore/aft reach of all physical leg rods, relative to each hip.

        Capsules are a segment plus a radius ball: projecting their entire shape
        includes knee/link protrusion that wheel-center offsets cannot measure.
        This is geometry only; no joint pose or angle range is prescribed.
        """
        forward = self.rotation_matrix()[:, 0]
        result = {}
        for side, hip, ids in zip(('left', 'right'), self.hip_sites, self.leg_capsules):
            center = (self.data.geom_xpos[ids] - self.data.site_xpos[hip]) @ forward
            axis = self.data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2] @ forward
            span = self.model.geom_size[ids, 0] + self.model.geom_size[ids, 1] * np.abs(axis)
            result[f'leg_forward_reach_{side}_m'] = float(max(0., np.max(center + span)))
            result[f'leg_backward_reach_{side}_m'] = float(max(0., np.max(-center + span)))
        return result

    def joint_velocities(self) -> np.ndarray:
        return np.asarray(self.data.qvel[self.hip_dof_adr], dtype=np.float64)

    def wheel_velocities(self) -> np.ndarray:
        return np.asarray(self.data.qvel[self.wheel_dof_adr], dtype=np.float64)

    # ---------------------------------------------------------------- 接触
    def contact_state(self, terrain_only: bool = False) -> tuple[np.ndarray, np.ndarray, float, float]:
        """返回 (轮法向力 L/R, 轮接地标志 L/R, 机身接地标志, 腾空标志)。"""
        wheel_force = np.zeros(2, dtype=np.float64)
        wheel_hit = np.zeros(2, dtype=np.float64)
        body_hit = 0.0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            mujoco.mj_contactForce(self.model, self.data, index, self._contact_force)
            normal = abs(float(self._contact_force[0]))
            for side, geom in enumerate(self.wheel_geoms):
                other = geom2 if geom1 == geom else geom1
                if geom in (geom1, geom2) and (not terrain_only or self.model.geom_bodyid[other] == 0):
                    wheel_force[side] += normal
                    if normal > CONTACT_FORCE_THRESHOLD:
                        wheel_hit[side] = 1.0
            if body_hit == 0.0 and any(g in (geom1, geom2) for g in self.body_geoms):
                if normal > CONTACT_FORCE_THRESHOLD:
                    body_hit = 1.0
        airborne = 1.0 if (wheel_hit.sum() == 0.0 and body_hit == 0.0) else 0.0
        return wheel_force, wheel_hit, body_hit, airborne

    def body_contact_with(self, other_geoms) -> bool:
        """Whether a chassis collision geom has a loaded contact with given geoms."""
        other_geoms = set(int(g) for g in other_geoms)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if not (geom1 in self.body_geoms or geom2 in self.body_geoms):
                continue
            other = geom2 if geom1 in self.body_geoms else geom1
            if other not in other_geoms:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, self._contact_force)
            if abs(float(self._contact_force[0])) > CONTACT_FORCE_THRESHOLD:
                return True
        return False

    def stair_contact_state(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return wheel-step contact, wheel-top support, and chassis-step contact."""
        state = self.stair_contact_details()
        return state['wheel_step_contact'], state['wheel_top_support'], state['body_step_contact']

    def stair_contact_details(self) -> dict:
        """One force/normal definition for training, landing and evaluation."""
        wheel_step = np.zeros(2, dtype=np.float64)
        top_force = np.zeros(2, dtype=np.float64)
        riser_force = np.zeros(2, dtype=np.float64)
        body_step = 0.0
        body_up = 0.0
        step_index = {geom: i for i, geom in enumerate(self.step_geoms)}
        wheel_index = {geom: i for i, geom in enumerate(self.wheel_geoms)}
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            wheel = geom1 if geom1 in wheel_index else geom2 if geom2 in wheel_index else None
            step = geom1 if geom1 in step_index else geom2 if geom2 in step_index else None
            if step is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, self._contact_force)
            if abs(float(self._contact_force[0])) <= CONTACT_FORCE_THRESHOLD:
                continue
            normal = abs(float(self._contact_force[0]))
            nz = abs(float(contact.frame[2]))
            top_z = self.model.geom_pos[step, 2] + self.model.geom_size[step, 2]
            on_top = nz > .7 and float(contact.pos[2]) >= top_z - .003
            if wheel is not None:
                side = wheel_index[wheel]
                wheel_step[side] = 1.0
                if on_top:
                    top_force[side] += normal * nz
                else:
                    riser_force[side] += normal
            other = geom2 if geom1 in self.body_geoms else geom1
            if (geom1 in self.body_geoms or geom2 in self.body_geoms) and other == step:
                body_step = 1.0
                if on_top:
                    body_up += normal * nz
        return dict(wheel_step_contact=wheel_step,
                    wheel_top_support=(top_force > CONTACT_FORCE_THRESHOLD).astype(float),
                    body_step_contact=body_step, stair_top_bearing_n=top_force,
                    stair_riser_normal_n=riser_force, stair_body_upward_normal_n=body_up)

    # ------------------------------------------------------- 域随机化
    def nominal(self) -> dict:
        """记录未随机化的基准值，供每 episode 恢复。"""
        return {
            "mass": self.model.body_mass.copy(),
            "inertia": self.model.body_inertia.copy(),
            "ipos": self.model.body_ipos.copy(),
            "friction": self.model.geom_friction.copy(),
            "damping": self.model.dof_damping.copy(),
        }

    def apply_randomization(self, base: dict, params: dict, *, refresh_constants=False) -> None:
        """把采样到的域随机化参数写进 MuJoCo 模型。

        骨骼质量、惯量、质心、轮子摩擦、关节阻尼都在这里改；
        控制器增益（关节 PD、电调力矩常数）由环境侧按同一批参数缩放。
        """
        m = self.model
        m.body_mass[:] = base["mass"]
        m.body_inertia[:] = base["inertia"]
        m.body_ipos[:] = base["ipos"]
        m.geom_friction[:] = base["friction"]
        m.dof_damping[:] = base["damping"]

        mass_scale = params["base_mass_scale"][0]
        m.body_mass[self.chassis_body] *= mass_scale
        m.body_inertia[self.chassis_body] *= params["base_inertia_scale"][0]
        m.body_ipos[self.chassis_body] += np.array([
            params["base_com_x"][0], params["base_com_y"][0], params["base_com_z"][0]
        ])
        fric = params["wheel_friction_scale"][0]
        for geom in (*self.wheel_geoms, self.ground_geom, *self.step_geoms):
            if geom >= 0:
                m.geom_friction[geom, 0] *= fric          # 滑动摩擦
        if self.hfield_geom >= 0:
            m.geom_friction[self.hfield_geom, 0] *= fric
        damp = params["joint_damping_scale"][0]
        m.dof_damping[self.hip_dof_adr] *= damp
        m.dof_damping[self.wheel_dof_adr] *= damp
        if refresh_constants:
            # Mass edits require derived subtree/inertia constants to be rebuilt.
            # mj_setConst uses data as scratch; retain the full integration state.
            signature = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(m, signature))
            mujoco.mj_getState(m, self.data, state, signature)
            mujoco.mj_setConst(m, self.data)
            mujoco.mj_setState(m, self.data, state, signature)
        mujoco.mj_forward(self.model, self.data)

    # ---------------------------------------------------------------- 地形
    def terrain_segment_label(self, x: float) -> str:
        """返回分段复杂地形中当前 X 坐标所属的区段标签。"""
        if not self.terrain_segments:
            return self.terrain_kind_active
        for idx, (x0, x1, name) in enumerate(self.terrain_segments):
            if x0 <= x <= x1:
                return f"[{idx}/{len(self.terrain_segments) - 1}] {name}" if idx > 0 else f"[0/{len(self.terrain_segments) - 1}] {name}"
        return "flat"

    def generate_segmented_complex_terrain(self, seed: int = 0) -> str:
        """在单个连续场景中沿 +X 分段排布全部复杂地形（重置不切换）。"""
        if self.terrain.kind not in ("complex", "all") or self.hfield_id < 0:
            self.terrain_kind_active = "flat"
            return "flat"
        nrow = int(self.model.hfield_nrow[self.hfield_id])
        ncol = int(self.model.hfield_ncol[self.hfield_id])
        adr = int(self.model.hfield_adr[self.hfield_id])
        rng = np.random.default_rng(int(seed))

        xs = np.linspace(-self.hfield_half_x, self.hfield_half_x, ncol)
        ys = np.linspace(-self.hfield_half_y, self.hfield_half_y, nrow)
        X, Y = np.meshgrid(xs, ys)
        Z = np.zeros_like(X, dtype=np.float64)

        lv = max(1, min(int(self.terrain.complex_level), 3))

        def smooth_band(x0: float, x1: float, ramp: float = 0.45) -> np.ndarray:
            rise = np.clip((X - x0) / ramp, 0.0, 1.0)
            fall = np.clip((x1 - X) / ramp, 0.0, 1.0)
            rise = rise * rise * (3.0 - 2.0 * rise)
            fall = fall * fall * (3.0 - 2.0 * fall)
            return rise * fall

        self.terrain_segments = [
            (-self.hfield_half_x, 1.5, "flat"),
            (1.5, 5.0, "rough"),
            (5.0, 8.5, "undulating"),
            (8.5, 12.5, "asymmetric"),
            (12.5, 16.5, "side_slope"),
            (16.5, 20.0, "bumps_steps"),
            (20.0, 23.5, "ramp_crest"),
        ]
        if self.terrain.kind == "all":
            n_up = max(1, int(self.terrain.num_steps))
            sd = float(self.terrain.step_depth) if self.terrain.step_depth > 0.0 else 0.30
            x_stairs_end = 25.0 + sd * (2 * n_up - 1) + 3.0
            self.terrain_segments.extend([
                (23.5, 25.0, "flat_approach"),
                (25.0, x_stairs_end, f"stairs_{int(round(self.terrain.step_height * 100))}cm_l{n_up}"),
                (x_stairs_end, self.hfield_half_x, "flat_finish"),
            ])

        # 1. rough: 粗糙碎石颠簸 [1.5, 5.0]
        noise = rng.normal(0.0, 1.0, size=(nrow, ncol))
        kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
        for _ in range(1 if lv >= 2 else 2):
            noise = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, noise)
            noise = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, noise)
        noise = (noise - noise.min()) / max(1e-6, float(noise.max() - noise.min()))
        rough_amp = 0.038 if lv == 1 else (0.048 if lv == 2 else 0.058)
        Z += smooth_band(1.5, 5.0, ramp=0.40) * (noise * rough_amp)

        # 2. undulating: 连续起伏波浪 [5.0, 8.5]
        u_a1 = 0.055 if lv == 1 else (0.072 if lv == 2 else 0.090)
        u_a2 = 0.022 if lv == 1 else (0.030 if lv == 2 else 0.038)
        p1 = X * np.cos(0.35) + Y * np.sin(0.35)
        p2 = X * np.cos(1.10) + Y * np.sin(1.10)
        z_und = u_a1 * 0.5 * (1.0 + np.sin(2.0 * np.pi * p1 / 2.0)) + u_a2 * 0.5 * (1.0 + np.sin(2.0 * np.pi * p2 / 1.1))
        Z += smooth_band(5.0, 8.5, ramp=0.45) * z_und

        # 3. asymmetric: 左右非对称搓板路 [8.5, 12.5]（左右轮反相触发双腿独立悬架）
        if self.terrain.kind == "all":
            asym_amp = 0.034 if lv == 1 else (0.044 if lv == 2 else 0.056)
        else:
            asym_amp = 0.040 if lv == 1 else (0.055 if lv == 2 else 0.070)
        wave = np.sin(2.0 * np.pi * (X - 8.5) / 0.95) * np.sin(2.0 * np.pi * (Y + 0.18) / 0.72)
        z_asym = asym_amp * 0.5 * (1.0 + np.tanh(2.5 * wave))
        Z += smooth_band(8.5, 12.5, ramp=0.45) * z_asym

        # 4. side_slope: 横向斜坡 [12.5, 16.5]（沿 Y 倾斜，直观检验主动悬架水平保持）
        slope_deg = 8.5 if lv == 1 else (10.5 if lv == 2 else 12.0)
        y_clamped = np.clip(Y, -0.75, 0.75)
        z_side = np.clip(0.16 + y_clamped * np.tan(np.radians(slope_deg)), 0.0, 0.45)
        Z += smooth_band(12.5, 16.5, ramp=1.20) * z_side

        # 5. bumps_steps: 减速带/可滚越低路缘 [16.5, 20.0]（标定至 <= 0.7R 轮径，靠轮子平滑滚过）
        if self.terrain.kind == "all":
            step_h = 0.032 if lv == 1 else (0.038 if lv == 2 else 0.048)
            sharp = 3.5 if lv == 1 else (4.5 if lv == 2 else 6.0)
        else:
            step_h = 0.042 if lv == 1 else (0.055 if lv == 2 else 0.068)
            sharp = 6.0 if lv == 1 else (10.0 if lv == 2 else 14.0)
        z_bump = step_h * 0.5 * (1.0 + np.tanh(sharp * np.sin(np.pi * (X - 16.5) / 0.65)))
        Z += smooth_band(16.5, 20.0, ramp=0.35) * z_bump

        # 6. ramp_crest: 纵坡坡顶 [20.0, 23.5]（C1 光滑余弦坡，坡底/坡顶零折角，最大坡度严格等于 crest_deg）
        if self.terrain.kind == "all":
            crest_deg = 8.5 if lv == 1 else (10.5 if lv == 2 else 13.0)
            half_w = 1.75
            u = np.clip((X - 21.75) / half_w, -1.0, 1.0)
            peak_h = min(0.45, (2.0 * half_w / np.pi) * np.tan(np.radians(crest_deg)))
            z_crest = peak_h * 0.5 * (1.0 + np.cos(np.pi * u))
            Z += z_crest
        else:
            crest_deg = 10.0 if lv == 1 else (13.0 if lv == 2 else 16.0)
            z_crest = np.clip((1.75 - np.abs(X - 21.75)) * np.tan(np.radians(crest_deg)), 0.0, 0.50)
            Z += smooth_band(20.0, 23.5, ramp=0.30) * z_crest

        norm = np.clip(Z / self.hfield_z_scale, 0.0, 1.0).astype(np.float32)
        self.model.hfield_data[adr:adr + nrow * ncol] = norm.ravel()
        self.terrain_kind_active = "segmented"
        self._segmented_generated = True
        return "segmented"

    def generate_complex_terrain(self, rng: np.random.Generator | None = None) -> str:
        """为 complex 地形生成本回合的高度场（平地/起伏/坡道/粗糙颠簸/低台阶）。"""
        if self.terrain.kind not in ("complex", "all") or self.hfield_id < 0:
            self.terrain_kind_active = "flat"
            return "flat"
        if self.terrain.layout in ("segmented", "all"):
            if not self._segmented_generated:
                return self.generate_segmented_complex_terrain(seed=0)
            return "segmented"
        if self.terrain.layout == "flat":
            nrow = int(self.model.hfield_nrow[self.hfield_id])
            ncol = int(self.model.hfield_ncol[self.hfield_id])
            adr = int(self.model.hfield_adr[self.hfield_id])
            self.model.hfield_data[adr:adr + nrow * ncol] = 0.0
            self.terrain_kind_active = "flat"
            return "flat"
        nrow = int(self.model.hfield_nrow[self.hfield_id])
        ncol = int(self.model.hfield_ncol[self.hfield_id])
        adr = int(self.model.hfield_adr[self.hfield_id])
        if rng is None:
            self.model.hfield_data[adr:adr + nrow * ncol] = 0.0
            self.terrain_kind_active = "flat"
            return "flat"

        level = int(self.terrain.complex_level)
        if level <= 0:
            kind = str(rng.choice(
                ["flat", "undulating", "slope", "rough", "bumps_steps"],
                p=[0.25, 0.30, 0.20, 0.15, 0.10],
            ))
        else:
            probs = {
                1: [0.20, 0.20, 0.20, 0.15, 0.15, 0.10],
                2: ([0.18, 0.18, 0.18, 0.16, 0.15, 0.15] if self.terrain.kind == "all"
                    else [0.15, 0.15, 0.20, 0.20, 0.15, 0.15]),
            }.get(level, [0.10, 0.15, 0.20, 0.20, 0.15, 0.20])
            kind = str(rng.choice(
                ["flat", "undulating", "slope", "asymmetric", "rough", "bumps_steps"],
                p=probs,
            ))
        self.terrain_kind_active = kind
        if kind == "flat":
            self.model.hfield_data[adr:adr + nrow * ncol] = 0.0
            return kind

        half = self.hfield_half_extent
        xs = np.linspace(-half, half, ncol)
        ys = np.linspace(-half, half, nrow)
        X, Y = np.meshgrid(xs, ys)  # shape (nrow, ncol): row=y, col=x

        if level <= 0:
            if kind == "undulating":
                amp1 = float(rng.uniform(0.025, 0.065))
                amp2 = float(rng.uniform(0.010, 0.030))
                k1 = 2.0 * np.pi / float(rng.uniform(1.6, 3.2))
                k2 = 2.0 * np.pi / float(rng.uniform(1.0, 2.0))
                th1 = float(rng.uniform(0.0, np.pi))
                th2 = float(rng.uniform(0.0, np.pi))
                ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
                ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
                p1 = X * np.cos(th1) + Y * np.sin(th1)
                p2 = X * np.cos(th2) + Y * np.sin(th2)
                Z = amp1 * (1.0 + np.sin(k1 * p1 + ph1)) * 0.5 + amp2 * (1.0 + np.sin(k2 * p2 + ph2)) * 0.5
            elif kind == "slope":
                grade = float(np.tan(np.radians(rng.uniform(4.0, 11.0))))
                th = float(rng.uniform(0.0, 2.0 * np.pi))
                proj = X * np.cos(th) + Y * np.sin(th)
                Z = np.clip((proj + 1.5) * grade, 0.0, 0.26)
            elif kind == "rough":
                noise = rng.normal(0.0, 1.0, size=(nrow, ncol))
                kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
                for _ in range(2):
                    noise = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, noise)
                    noise = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, noise)
                noise = (noise - noise.min()) / max(1e-6, float(noise.max() - noise.min()))
                amp = float(rng.uniform(0.018, 0.042))
                Z = noise * amp
            else:  # bumps_steps
                th = float(rng.uniform(0.0, np.pi))
                proj = X * np.cos(th) + Y * np.sin(th)
                step_w = float(rng.uniform(0.45, 0.80))
                step_h = float(rng.uniform(0.020, 0.045))
                wave = np.sin(np.pi * proj / step_w)
                Z = np.where(np.abs(proj) > 0.35, step_h * 0.5 * (1.0 + np.tanh(3.0 * wave)), 0.0)
        else:
            # Progressive outdoor complex terrain curriculum (L1 -> L2 -> L3)
            lv = min(level, 3)
            r_origin = np.hypot(X, Y)
            clear = np.clip((r_origin - 0.30) / 0.25, 0.0, 1.0)
            if kind == "undulating":
                a1_lo, a1_hi = (0.035, 0.080) if lv == 1 else ((0.045, 0.100) if lv == 2 else (0.055, 0.120))
                a2_lo, a2_hi = (0.015, 0.035) if lv == 1 else ((0.020, 0.045) if lv == 2 else (0.025, 0.055))
                amp1 = float(rng.uniform(a1_lo, a1_hi))
                amp2 = float(rng.uniform(a2_lo, a2_hi))
                k1 = 2.0 * np.pi / float(rng.uniform(1.3, 2.8))
                k2 = 2.0 * np.pi / float(rng.uniform(0.75, 1.6))
                th1 = float(rng.uniform(0.0, np.pi))
                th2 = th1 + float(rng.uniform(0.35, 1.25))
                ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
                ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
                p1 = X * np.cos(th1) + Y * np.sin(th1)
                p2 = X * np.cos(th2) + Y * np.sin(th2)
                Z = amp1 * (1.0 + np.sin(k1 * p1 + ph1)) * 0.5 + amp2 * (1.0 + np.sin(k2 * p2 + ph2)) * 0.5
            elif kind == "slope":
                if self.terrain.kind == "all":
                    deg_lo, deg_hi = (5.0, 10.0) if lv == 1 else ((6.0, 12.5) if lv == 2 else (8.0, 15.0))
                else:
                    deg_lo, deg_hi = (6.0, 14.0) if lv == 1 else ((8.0, 17.0) if lv == 2 else (10.0, 20.0))
                grade = float(np.tan(np.radians(rng.uniform(deg_lo, deg_hi))))
                th = float(rng.uniform(0.0, 2.0 * np.pi))
                proj = X * np.cos(th) + Y * np.sin(th)
                u_slope = float(rng.random())
                if self.terrain.kind == "all" and u_slope < 0.40:
                    # Dedicated cross-slope (side_slope along Y) to train active L/R leg roll leveling
                    sign_y = -1.0 if rng.random() < 0.5 else 1.0
                    y_clamped = np.clip(Y, -1.2, 1.2)
                    Z = np.clip(0.24 + sign_y * y_clamped * grade, 0.0, 0.50)
                elif u_slope < 0.70 if self.terrain.kind == "all" else u_slope < 0.50:
                    # Continuous ramp (includes uphill, downhill, and cross-slope depending on heading)
                    Z = np.clip((proj + 2.0) * grade, 0.0, 0.50)
                else:
                    # Symmetric ridge / C1 smooth cosine crest transition
                    crest = float(rng.uniform(1.5, 3.0))
                    if self.terrain.kind == "all":
                        u = np.clip((proj - 1.5) / crest, -1.0, 1.0)
                        peak_h = min(0.45, (2.0 * crest / np.pi) * grade)
                        Z = peak_h * 0.5 * (1.0 + np.cos(np.pi * u))
                    else:
                        Z = np.clip((crest - np.abs(proj - 1.5)) * grade, 0.0, 0.52)
            elif kind == "asymmetric":
                # Staggered left-right bumps / washboard forcing independent leg suspension
                if self.terrain.kind == "all":
                    h_lo, h_hi = (0.020, 0.038) if lv == 1 else ((0.025, 0.048) if lv == 2 else (0.035, 0.062))
                else:
                    h_lo, h_hi = (0.025, 0.050) if lv == 1 else ((0.035, 0.070) if lv == 2 else (0.045, 0.085))
                amp = float(rng.uniform(h_lo, h_hi))
                th = float(rng.uniform(0.0, np.pi))
                along = X * np.cos(th) + Y * np.sin(th)
                across = -X * np.sin(th) + Y * np.cos(th)
                wl_x = float(rng.uniform(0.65, 1.25))
                wl_y = float(rng.uniform(0.55, 0.90))  # ~2x wheel track so L/R wheels see opposite phase
                wave = np.sin(2.0 * np.pi * along / wl_x) * np.sin(2.0 * np.pi * across / wl_y)
                Z = clear * amp * 0.5 * (1.0 + np.tanh(2.5 * wave))
            elif kind == "rough":
                noise = rng.normal(0.0, 1.0, size=(nrow, ncol))
                kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
                passes = 1 if lv >= 2 else 2
                for _ in range(passes):
                    noise = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, noise)
                    noise = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, noise)
                noise = (noise - noise.min()) / max(1e-6, float(noise.max() - noise.min()))
                a_lo, a_hi = (0.025, 0.050) if lv == 1 else ((0.030, 0.060) if lv == 2 else (0.035, 0.070))
                Z = noise * float(rng.uniform(a_lo, a_hi))
            else:  # bumps_steps: rollable speed bumps & low curbs calibrated to wheel radius
                th = float(rng.uniform(0.0, np.pi))
                proj = X * np.cos(th) + Y * np.sin(th)
                step_w = float(rng.uniform(0.45, 0.85))
                if self.terrain.kind == "all":
                    h_lo, h_hi = (0.020, 0.035) if lv == 1 else ((0.025, 0.042) if lv == 2 else (0.032, 0.055))
                    sharp = 3.5 if lv == 1 else (4.5 if lv == 2 else 6.0)
                else:
                    h_lo, h_hi = (0.030, 0.055) if lv == 1 else ((0.035, 0.070) if lv == 2 else (0.045, 0.085))
                    sharp = 6.0 if lv == 1 else (10.0 if lv == 2 else 14.0)
                step_h = float(rng.uniform(h_lo, h_hi))
                wave = np.sin(np.pi * proj / step_w)
                Z = clear * step_h * 0.5 * (1.0 + np.tanh(sharp * wave))

        norm = np.clip(Z / self.hfield_z_scale, 0.0, 1.0).astype(np.float32)
        self.model.hfield_data[adr:adr + nrow * ncol] = norm.ravel()
        return kind

    def _hfield_height(self, x, y):
        """Bilinear interpolation of hfield surface height in world coordinates."""
        nrow = int(self.model.hfield_nrow[self.hfield_id])
        ncol = int(self.model.hfield_ncol[self.hfield_id])
        adr = int(self.model.hfield_adr[self.hfield_id])
        data = self.model.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
        dx = np.asarray(x, dtype=float) - self.hfield_center_x
        dy = np.asarray(y, dtype=float)
        in_bounds = (np.abs(dx) <= self.hfield_half_x) & (np.abs(dy) <= self.hfield_half_y)
        u = np.clip((dx + self.hfield_half_x) / (2.0 * self.hfield_half_x) * (ncol - 1), 0.0, ncol - 1.0 - 1e-6)
        v = np.clip((dy + self.hfield_half_y) / (2.0 * self.hfield_half_y) * (nrow - 1), 0.0, nrow - 1.0 - 1e-6)
        c0 = np.floor(u).astype(int)
        r0 = np.floor(v).astype(int)
        du = u - c0
        dv = v - r0
        h00 = data[r0, c0]
        h01 = data[r0, c0 + 1]
        h10 = data[r0 + 1, c0]
        h11 = data[r0 + 1, c0 + 1]
        h = (1.0 - dv) * ((1.0 - du) * h00 + du * h01) + dv * ((1.0 - du) * h10 + du * h11)
        return np.where(in_bounds, h * self.hfield_z_scale, 0.0)

    def support_height(self, x: float, y: float) -> float:
        """脚下支撑面高度（解析式，仅用于相对高度观测）。"""
        if self.terrain.kind == "all":
            return float(self.terrain_surface_height(float(x), float(y)))
        if self.terrain.kind == "complex" and self.hfield_id >= 0:
            return float(self._hfield_height(float(x), float(y)))
        if self.terrain.kind != "stairs":
            return 0.0
        if x < self.terrain.start_x:
            return 0.0
        level = int((x - self.terrain.start_x) // self.terrain.step_depth) + 1
        level = min(level, self.terrain.num_steps)
        return self.terrain.step_height * level

    def terrain_patch_height(self, base_pos: np.ndarray, yaw: float, span: float) -> float:
        """Mean down-scan over a yaw-aligned patch of actual static terrain boxes.

        The legacy point-height/scan interface stays unchanged. This privileged
        reward query respects finite box footprints and never scans the robot.
        """
        if self.terrain.kind not in ('stairs', 'complex', 'all'):
            return 0.0
        along, across = np.meshgrid(np.linspace(-span/2, span/2, 9),
                                   np.linspace(-span/2, span/2, 9))
        x = float(base_pos[0]) + np.cos(yaw)*along - np.sin(yaw)*across
        y = float(base_pos[1]) + np.sin(yaw)*along + np.cos(yaw)*across
        return float(self.terrain_surface_height(x, y).mean())

    def terrain_surface_height(self, x, y):
        """Actual finite terrain surface for scalar or broadcast XY queries."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        heights = (
            self._hfield_height(x, y)
            if (self.terrain.kind in ('complex', 'all') and self.hfield_id >= 0)
            else np.zeros_like(x)
        )
        if self.terrain.kind in ('stairs', 'all'):
            for geom in self.step_geoms:
                center, size = self.model.geom_pos[geom], self.model.geom_size[geom]
                hit = ((np.abs(x-center[0]) <= size[0]) &
                       (np.abs(y-center[1]) <= size[1]))
                heights = np.where(hit, np.maximum(heights, center[2]+size[2]), heights)
        return heights

    def terrain_scan(self, base_x: float, forward_x: np.ndarray) -> np.ndarray:
        """沿世界 +X 方向采样地形高度，返回相对当前支撑面的高度。

        平面地形下恒为 0 → 观测分布不随地形切换而突变。
        """
        support = self.support_height(base_x, 0.0)
        offsets = np.linspace(0.10, 0.90, forward_x.size)
        if self.terrain.kind not in ("stairs", "complex", "all"):
            return np.zeros(forward_x.size, dtype=np.float64)
        heights = np.array(
            [self.support_height(base_x + float(off), 0.0) for off in offsets],
            dtype=np.float64,
        )
        return heights - support

    def terrain_preview(
        self, base_pos: np.ndarray, yaw: float, forward_offsets: np.ndarray
    ) -> np.ndarray:
        """Sparse yaw-aligned height readings for a forward range/depth sensor."""
        position = np.asarray(base_pos, dtype=np.float64)
        direction = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
        support = self.support_height(float(position[0]), float(position[1]))
        return np.asarray([
            self.support_height(
                float(position[0] + offset * direction[0]),
                float(position[1] + offset * direction[1]),
            ) - support
            for offset in np.asarray(forward_offsets, dtype=np.float64)
        ], dtype=np.float64)

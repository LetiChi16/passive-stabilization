import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from shapely.geometry import Polygon, MultiPolygon
from shapely.set_operations import unary_union


def extract_polygon(geom):
    if isinstance(geom, Polygon):
        return geom
    elif isinstance(geom, MultiPolygon):
        for poly in geom.geoms:
            if not poly.is_empty and poly.area > 1e-10:
                return poly
    raise ValueError("No valid polygon found in geometry.")


def _rodrigues_rotate(points: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate 3D point(s) about a line through `origin` with direction `axis`."""
    if abs(angle_rad) < 1e-12:
        return points
    u = axis / np.linalg.norm(axis)
    p = points - origin
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    p_rot = p * c + np.cross(u, p) * s + np.outer(p @ u, u) * (1.0 - c)
    return p_rot + origin


class Panel:
    """Geometry of panel is defined in this class"""
    def __init__(self, length: float, width: float, normal_vector: np.ndarray, forward_vector: np.ndarray,
                 body: bool = True, two_sided: bool = None):
        self.body = body
        self.two_sided = (not body) if two_sided is None else two_sided
        self.length = length
        self.width = width
        self.body_normal_vector = normal_vector
        self.body_forward_vector = forward_vector
        self.vertices_body_frame = np.array
        self.polygon = Polygon
        self.panel_area = self.length * self.width
        self.mass = 0.1  # (kg)
        ### Panel origin in centre of panel ###
        self.vertices_panel_frame = np.array((
            [-self.length / 2, self.width / 2, 0],   # 0: rear left (tip)
            [-self.length / 2, -self.width / 2, 0],  # 1: rear right (tip)
            [self.length / 2, -self.width / 2, 0],   # 2: front right (hinge)
            [self.length / 2, self.width / 2, 0],    # 3: front left (hinge)
        ))
        body_frame_basis_vectors = np.array(np.vstack((self.body_forward_vector, self.body_normal_vector,
                                                       np.cross(self.body_normal_vector, self.body_forward_vector)))).T
        self.panel_forward_vector = np.array([1, 0, 0])
        self.panel_normal_vector = np.array([0, 0, 1])
        panel_frame_basis_vectors = np.array(
            np.vstack((self.panel_forward_vector,
                       self.panel_normal_vector,
                       np.cross(self.panel_normal_vector, self.panel_forward_vector)))
        ).T
        self.R_panel_to_body = body_frame_basis_vectors @ panel_frame_basis_vectors.T
        if body:
            self.vertices_body_frame = (self.R_panel_to_body @ self.vertices_panel_frame.T).T
        if not body:  # Rotate around hinge point (hinge point at origin)
            self.vertices_body_frame = self.vertices_panel_frame + np.array([-self.length / 2, 0, 0]).T
            self.vertices_body_frame = (self.R_panel_to_body @ self.vertices_body_frame.T).T

    def define_body_nodes(self, position_vector: np.ndarray):
        """Determine location of panel vertices in body frame"""
        self.vertices_body_frame = np.array(self.vertices_body_frame + position_vector)
        self.panel_center_body_frame = np.mean(self.vertices_body_frame, axis=0)
        return

    def projected_polygon(self, projection_plane: list) -> Polygon:
        """Create polygon from points making up panel shadow. Eclipsed by random particle generation"""
        x = np.dot((self.vertices_body_frame - projection_plane[-1]), projection_plane[0])
        y = np.dot((self.vertices_body_frame - projection_plane[-1]), projection_plane[1])
        projected_coords = np.vstack((x, y)).T
        self.polygon = Polygon(projected_coords)
        return self.polygon


class CubeSat:
    """Geometry of CubeSat is defined in this class

    Class which contains the geometric and mass specifications of the CubeSat. CubeSat is made up of Panel objects, and
    contains functions relating to updating the geometry, generating a 'shadow plane' normal to the particle velocity
    vector, and calculating the inertia tensor. Some of these properties are used directly in the PassiveStabilization
    class to run a simulation.
    """
    def __init__(self, settings: dict):
        geom = settings["properties"]
        self.x_len = geom["length"]
        self.y_width = geom["width"]
        self.z_width = geom["height"]
        self.panel_length = self.x_len if geom["panel_length"] is None else geom["panel_length"]
        self.panel_width = min(self.y_width, self.z_width) if geom["panel_width"] is None else geom["panel_width"]
        self._panel_angles = np.deg2rad(np.array(geom["panel_angles"]).astype(float))
        self.panel_cant_angles = np.broadcast_to(
            np.asarray(geom.get("panel_cant_deg", 0.0), dtype=float), (4,)
        ).copy()
        self.velocity = 1  # Dummy value
        self.thermal_area_scale = 1.0
        self.body_mass = geom["body_mass"]
        self.panel_mass = geom["panel_mass"]  # (kg), per panel
        if geom.get("center_of_mass") is not None:
            self.autocalc_com = False
            self.com = np.asarray(geom["center_of_mass"], dtype=float)
        else:
            self.autocalc_com = True
            self.com = np.array([-self.x_len / 2, 0.0, 0.0])
        if geom["inertia"] is not None:
            self.autocalc_inertia = False
            self._inertia = np.array(geom["inertia"])
        else:
            self.autocalc_inertia = True
            self._inertia = None
        self.calc_geometric_center()

        self._R_aero_to_body = np.eye(3)
        self.panel_polygons = [None] * 10
        self.rear_forward_vectors = []
        self.rear_normal_vectors = []
        self.panels = [None] * 10
        self.panel_vertices = [None] * 10

        ######## CREATION OF BODY PANEL COORDINATES ########
        self.body_panel_centres = [
            np.array([0, 0, 0]), np.array([-self.x_len, 0, 0]),
            np.array([-self.x_len / 2, self.y_width / 2, 0]), np.array([-self.x_len / 2, -self.y_width / 2, 0]),
            np.array([-self.x_len / 2, 0, self.z_width / 2]), np.array([-self.x_len / 2, 0, -self.z_width / 2]),
        ]
        self.body_normal_vectors = [
            np.array([1, 0, 0]), np.array([-1, 0, 0]),
            np.array([0, 1, 0]), np.array([0, -1, 0]),
            np.array([0, 0, 1]), np.array([0, 0, -1]),
        ]
        self.body_forward_vectors = [
            np.array([0, 0, 1]), np.array([0, 0, 1]),
            np.array([1, 0, 0]), np.array([1, 0, 0]),
            np.array([1, 0, 0]), np.array([1, 0, 0]),
        ]
        self.panel_hinges = [
            np.array([-self.x_len, self.y_width / 2, 0]),   # left
            np.array([-self.x_len, -self.y_width / 2, 0]),  # right
            np.array([-self.x_len, 0, self.z_width / 2]),   # upper
            np.array([-self.x_len, 0, -self.z_width / 2]),  # lower
        ]
        for idx, panel_center in enumerate(self.body_panel_centres):
            if idx < 2:
                panel = Panel(self.z_width, self.y_width, self.body_normal_vectors[idx], self.body_forward_vectors[idx])
            elif 1 < idx < 4:
                panel = Panel(self.x_len, self.z_width, self.body_normal_vectors[idx], self.body_forward_vectors[idx])
            else:
                panel = Panel(self.x_len, self.y_width, self.body_normal_vectors[idx], self.body_forward_vectors[idx])
            panel.define_body_nodes(panel_center)
            self.panels[idx] = panel
            self.panel_vertices[idx] = panel.vertices_body_frame  # type: ignore

        ######## CREATION OF REAR PANEL COORDINATES ########
        self.create_rear_panels()
        for ep in geom.get("extra_panels", []):
            n_vec = np.asarray(ep["normal"], dtype=float)
            n_vec /= np.linalg.norm(n_vec)
            f_vec = np.asarray(ep["forward"], dtype=float)
            f_vec /= np.linalg.norm(f_vec)
            panel = Panel(
                length=float(ep["length"]),
                width=float(ep["width"]),
                normal_vector=n_vec,
                forward_vector=f_vec,
                body=False,
                two_sided=bool(ep.get("two_sided", True)),
            )
            panel.mass = float(ep.get("mass", 0.0))
            panel.define_body_nodes(np.asarray(ep["hinge"], dtype=float))
            self.panels.append(panel)
            self.panel_vertices.append(panel.vertices_body_frame)

        if self.autocalc_com:
            self.calculate_com()
        if self._inertia is None:
            self.calculate_inertia()
        self.update_bounding_box()

        ######## PROJECT CUBESAT ONTO NORMAL PLANE VELOCITY VECTOR ########
        self.particle_velocity_vector_b = self._R_aero_to_body.T @ np.array([-self.velocity, 0, 1e-12])
        self.shadow_projection_axis_system = [np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([0, 0, 0])]
        self.project_panels()

    def create_rear_panels(self):
        """Given specified geometry, generate aft panels as Panel objects and apply optional cant angles."""
        self.rear_forward_vectors = [
            np.array([np.cos(self._panel_angles[0]), -np.sin(self._panel_angles[0]), 0]),  # left
            np.array([np.cos(self._panel_angles[1]), np.sin(self._panel_angles[1]), 0]),   # right
            np.array([np.cos(self._panel_angles[2]), 0, -np.sin(self._panel_angles[2])]),  # upper
            np.array([np.cos(self._panel_angles[3]), 0, np.sin(self._panel_angles[3])]),   # lower
        ]
        self.rear_normal_vectors = [
            np.array([np.sin(self._panel_angles[0]), np.cos(self._panel_angles[0]), 0]),   # left
            np.array([np.sin(self._panel_angles[1]), -np.cos(self._panel_angles[1]), 0]),  # right
            np.array([np.sin(self._panel_angles[2]), 0, np.cos(self._panel_angles[2])]),   # upper
            np.array([np.sin(self._panel_angles[3]), 0, -np.cos(self._panel_angles[3])]),  # lower
        ]
        for idx, hinge_location in enumerate(self.panel_hinges):
            panel = Panel(self.panel_length, self.panel_width, self.rear_normal_vectors[idx],
                          self.rear_forward_vectors[idx], body=False)
            panel.mass = self.panel_mass
            panel.define_body_nodes(hinge_location)
            self.panels[6 + idx] = panel
            self.panel_vertices[6 + idx] = panel.vertices_body_frame  # type: ignore
        self.apply_all_panel_cants()
        return

    def apply_panel_cant(self, panel_idx: int, cant_deg: float):
        """Twist rear panel `panel_idx` by `cant_deg` around its spanwise centerline for aerodynamic roll coupling."""
        if abs(cant_deg) < 1e-12:
            return
        panel = self.panels[panel_idx]
        verts = np.asarray(panel.vertices_body_frame, dtype=float)
        hinge_mid = 0.5 * (verts[2] + verts[3])
        tip_mid = 0.5 * (verts[0] + verts[1])
        span_axis = tip_mid - hinge_mid
        if np.linalg.norm(span_axis) < 1e-12:
            return

        angle_rad = np.deg2rad(cant_deg)
        verts_canted = _rodrigues_rotate(verts, hinge_mid, span_axis, angle_rad)
        panel.vertices_body_frame = verts_canted
        self.panel_vertices[panel_idx] = verts_canted
        panel.panel_center_body_frame = np.mean(verts_canted, axis=0)

        # Rotate normal and local-to-body orientation matrix by the same twist
        panel.body_normal_vector = _rodrigues_rotate(
            panel.body_normal_vector[None, :], np.zeros(3), span_axis, angle_rad
        )[0]
        panel.body_normal_vector /= np.linalg.norm(panel.body_normal_vector)
        panel.R_panel_to_body = _rodrigues_rotate(
            panel.R_panel_to_body.T, np.zeros(3), span_axis, angle_rad
        ).T

    def apply_all_panel_cants(self):
        """Apply cant ("pinwheel") angles to all 4 rear panels (panels[6:10])."""
        for i in range(4):
            if 6 + i < len(self.panels) and self.panels[6 + i] is not None:
                self.apply_panel_cant(6 + i, float(self.panel_cant_angles[i]))

    def calculate_com(self):
        """Automatically calculate center of mass of satellite (body + all non-body panels)."""
        body_center = np.array([-self.x_len / 2, 0.0, 0.0])
        non_body = [p for p in self.panels if not p.body]
        total_mass = self.body_mass + sum(p.mass for p in non_body)
        weighted_pos = self.body_mass * body_center + sum(
            p.mass * p.panel_center_body_frame for p in non_body
        )
        self.com = weighted_pos / total_mass
        return self.com

    def project_panels(self):
        """Construct 2D plane normal to velocity vector in which impacting particles can be generated"""
        velocity_unit_vector_b = self.particle_velocity_vector_b / np.linalg.norm(self.particle_velocity_vector_b)
        origin = self.geometric_center
        x = np.cross(np.cross(velocity_unit_vector_b, np.array([1, 0, 0])), velocity_unit_vector_b)
        if np.linalg.norm(x) < 1e-9:
            x = np.cross(np.cross(velocity_unit_vector_b, np.array([0, 1, 0])), velocity_unit_vector_b)
        x /= np.linalg.norm(x)
        y = np.cross(velocity_unit_vector_b, x)
        y /= np.linalg.norm(y)
        self.shadow_projection_axis_system = [x, y, velocity_unit_vector_b, origin]
        return

    def generate_impacting_particles(self, n_particles: int = 1):
        """Generate parallel-beam particle impacts."""
        n_panels = len(self.panels)
        impact_points = np.zeros((n_panels, n_particles, 3))
        impact_array = np.zeros((n_particles, n_panels), dtype=int)
        points_x = np.random.uniform(-self.max_dist_from_geom_center, self.max_dist_from_geom_center, n_particles)
        points_y = np.random.uniform(-self.max_dist_from_long_axis, self.max_dist_from_long_axis, n_particles)
        x_shadow, y_shadow, v_particle, orig = self.shadow_projection_axis_system
        points_3d = (points_x * x_shadow[:, None] + points_y * y_shadow[:, None]).T + orig

        particle_velocity_vectors = np.tile(self.particle_velocity_vector_b, (n_particles, 1))
        l_ = np.tile(self.particle_velocity_vector_b / np.linalg.norm(self.particle_velocity_vector_b),
                     (n_particles, 1))
        l0_ = np.squeeze(points_3d)
        d = np.full((n_particles, n_panels), np.nan)
        for idx, panel in enumerate(self.panels):
            dot = np.einsum('ij,ij->i', np.tile(panel.body_normal_vector, (n_particles, 1)), particle_velocity_vectors)
            if not panel.two_sided:
                indices_of_particles_facing_this_panel = np.where(dot < -1e-12)[0]
            else:
                indices_of_particles_facing_this_panel = np.where(np.abs(dot) > 1e-12)[0]
            if indices_of_particles_facing_this_panel.size > 0:
                p0 = np.tile(np.squeeze(panel.panel_center_body_frame),
                             (len(indices_of_particles_facing_this_panel), 1))
                n = np.tile(panel.body_normal_vector, (len(indices_of_particles_facing_this_panel), 1))
                l = l_[indices_of_particles_facing_this_panel]
                l0 = l0_[indices_of_particles_facing_this_panel]
                d[:, idx] = np.einsum('ij,ij->i', (p0 - l0), n) / np.einsum('ij,ij->i', l, n)
                p = l0 + l * (d[:, idx])[:, None]
                impact_points[idx, indices_of_particles_facing_this_panel, :] = p

                panel_corners = panel.vertices_body_frame
                panel_corners_shifted_by_one = np.vstack((panel.vertices_body_frame[1:, :], panel.vertices_body_frame[0, :]))
                edge_vectors = panel_corners_shifted_by_one - panel_corners
                node_to_point = p[:, None, :] - panel_corners[None, :, :]
                cross_corner_impact = np.cross(edge_vectors, node_to_point)
                direction = np.einsum('ijk,ik->ij', cross_corner_impact, n)
                if not panel.two_sided:
                    panel_impact = np.all(direction > 0, axis=1)
                else:
                    panel_impact = np.logical_or(
                        np.all(direction > 0, axis=1),
                        np.all(direction < 0, axis=1))
                impact_array[:, idx] = panel_impact
        distances = np.where(impact_array == 1, d, np.inf)
        particle_indices = (np.arange(n_particles))[~np.all(np.isinf(distances), axis=1)]
        indices_of_impacted_panels = np.argmin(distances, axis=1)
        indices_of_impacted_panels = indices_of_impacted_panels[particle_indices]
        impact_3D_coordinates_constr_frame = impact_points[indices_of_impacted_panels, particle_indices, :]
        return [indices_of_impacted_panels, impact_3D_coordinates_constr_frame, points_3d]

    def trace_rays(self, origins: np.ndarray, directions: np.ndarray,
                   exclude_panel: np.ndarray = None):
        """
        Vectorized Möller-Trumbore ray-quad intersection for arbitrary per-ray directions.
        Respects `panel.two_sided` and returns (hit_panel_idx, hit_coords, hit_mask).
        """
        n_rays = len(origins)
        best_t = np.full(n_rays, np.inf)
        best_panel = np.full(n_rays, -1, dtype=int)
        eps = 1e-9

        for p_idx, panel in enumerate(self.panels):
            v = np.asarray(panel.vertices_body_frame, dtype=float)
            dot_dn = directions @ panel.body_normal_vector
            if not panel.two_sided:
                face_valid = dot_dn < -1e-12
            else:
                face_valid = np.abs(dot_dn) > 1e-12
            if exclude_panel is not None:
                face_valid &= (exclude_panel != p_idx)
            if not np.any(face_valid):
                continue

            for tri in ((v[0], v[1], v[2]), (v[0], v[2], v[3])):
                e1 = tri[1] - tri[0]
                e2 = tri[2] - tri[0]
                h = np.cross(directions, e2)
                a = h @ e1
                valid = face_valid & (np.abs(a) > eps)
                if not np.any(valid):
                    continue

                f = 1.0 / a[valid]
                s = origins[valid] - tri[0]
                u = f * np.einsum("ij,ij->i", s, h[valid])
                q = np.cross(s, e1)
                v_bar = f * np.einsum("ij,ij->i", directions[valid], q)
                t = f * (q @ e2)

                hit_local = (u >= 0.0) & (v_bar >= 0.0) & ((u + v_bar) <= 1.0) & (t > 1e-7)
                idx_valid = np.nonzero(valid)[0][hit_local]
                t_hit = t[hit_local]
                closer = t_hit < best_t[idx_valid]
                idx_win = idx_valid[closer]
                best_t[idx_win] = t_hit[closer]
                best_panel[idx_win] = p_idx

        hit_mask = best_panel >= 0
        hit_coords = origins[hit_mask] + best_t[hit_mask, None] * directions[hit_mask]
        return best_panel[hit_mask], hit_coords, hit_mask

    def generate_thermal_particles(self, n_particles: int, speed_ratio: float,
                                   rng: np.random.Generator = None):
        """
        Sample particles with Maxwellian thermal velocity spread (finite speed ratio S = V / c_mp).
        Uses the shadow-plane basis (long axis -> a, short axis -> b) with 3-sigma thermal padding.
        Returns (impact_panel_indices, impact_coords, impact_velocities).
        """
        rng = np.random.default_rng() if rng is None else rng
        v_bulk = np.asarray(self.particle_velocity_vector_b, dtype=float)
        V = np.linalg.norm(v_bulk)
        d_hat = v_bulk / V

        # Reuse shadow_projection_axis_system so x_sh aligns with long axis (a) and y_sh with short axis (b)
        e1, e2, _, orig = self.shadow_projection_axis_system

        a = self.max_dist_from_geom_center
        b = self.max_dist_from_long_axis
        standoff = 1.15 * max(a, b)
        sigma_v = V / (np.sqrt(2.0) * float(speed_ratio))

        # Pad spawn box so thermally drifting particles can still enter the edges of the satellite
        pad = 3.0 * standoff * (sigma_v / V)
        a_pad = a + pad
        b_pad = b + pad
        self.thermal_area_scale = float((a_pad * b_pad) / max(a * b, 1e-12))

        u_s = rng.uniform(-a_pad, a_pad, n_particles)
        v_s = rng.uniform(-b_pad, b_pad, n_particles)
        origins = (orig - standoff * d_hat)[None, :] + u_s[:, None] * e1 + v_s[:, None] * e2

        v_particles = v_bulk[None, :] + rng.normal(0.0, sigma_v, size=(n_particles, 3))
        # Keep only particles moving forward toward the satellite
        v_fwd = v_particles @ d_hat
        forward = v_fwd > 0.0
        origins = origins[forward]
        v_particles = v_particles[forward]
        directions = v_particles / np.linalg.norm(v_particles, axis=1, keepdims=True)

        hit_idx, hit_coords, hit_mask = self.trace_rays(origins, directions)
        return hit_idx, hit_coords, v_particles[hit_mask]

    def trace_secondary_bounces(self, hit_panel_indices: np.ndarray, hit_coords: np.ndarray,
                                incoming_velocities: np.ndarray, v_re: float,
                                rng: np.random.Generator = None):
        """
        Sample cosine-weighted (Lambertian) diffuse re-emission directions and trace a 2nd bounce.
        Returns (sec_panel_indices, sec_coords, sec_velocities).
        """
        rng = np.random.default_rng() if rng is None else rng
        n_hit = len(hit_panel_indices)
        if n_hit == 0:
           return np.empty(0, dtype=int), np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=bool)

        normals = np.array([self.panels[i].body_normal_vector for i in hit_panel_indices])
        v_dot_n = np.einsum("ij,ij->i", incoming_velocities, normals)
        n_out = normals * np.where(v_dot_n <= 0.0, 1.0, -1.0)[:, None]

        u1 = rng.uniform(0.0, 1.0, n_hit)
        u2 = rng.uniform(0.0, 2.0 * np.pi, n_hit)
        r_disk = np.sqrt(u1)
        x_loc = r_disk * np.cos(u2)
        y_loc = r_disk * np.sin(u2)
        z_loc = np.sqrt(np.maximum(0.0, 1.0 - u1))

        ref = np.where(
            np.abs(n_out[:, 0:1]) < 0.9,
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        )
        t1 = np.cross(n_out, ref)
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(n_out, t1)

        re_dirs = x_loc[:, None] * t1 + y_loc[:, None] * t2 + z_loc[:, None] * n_out
        sec_origins = hit_coords + 1e-6 * n_out
        sec_idx, sec_coords, sec_mask = self.trace_rays(sec_origins, re_dirs, exclude_panel=hit_panel_indices)
        sec_vel = v_re * re_dirs[sec_mask]
        return sec_idx, sec_coords, sec_vel, sec_mask

    def calc_geometric_center(self):
        """Determine the 'geometric center', which helps minimise the size of the shadow plane"""
        self.geometric_center = np.array(
            [-(self.x_len + self.panel_length * max(np.cos(self._panel_angles))) / 2, 0, 0])
        return

    def calculate_inertia(self):
        """Automatically calculate CubeSat inertia tensor about the centre of mass (body frame)."""
        if not self.autocalc_inertia:
            return
        com = np.asarray(self.com, float)
        shift = lambda m, d: m * (d @ d * np.eye(3) - np.outer(d, d))
        I = self.body_mass / 12 * np.diag([self.y_width ** 2 + self.z_width ** 2,
                                           self.x_len ** 2 + self.z_width ** 2,
                                           self.x_len ** 2 + self.y_width ** 2])
        I += shift(self.body_mass, np.array([-self.x_len / 2, 0, 0]) - com)

        for panel in [p for p in self.panels if not p.body]:
            m, l, w = panel.mass, panel.length, panel.width
            R = panel.R_panel_to_body
            I_cm = m / 12 * np.diag([w ** 2, l ** 2, l ** 2 + w ** 2])
            I += R @ I_cm @ R.T + shift(m, panel.panel_center_body_frame - com)
        self._inertia = I
        self.inertia_inv = np.linalg.inv(I)

    ###### RE-CALCULATE THE NORMAL PLANE WHEN THE VELOCITY VECTOR CHANGES #######
    @property
    def R_aero_to_body(self):
        return self._R_aero_to_body

    @R_aero_to_body.setter
    def R_aero_to_body(self, new_R_a_b):
        self._R_aero_to_body = new_R_a_b

    def set_flow_direction(self, v_particle_body):
        """Set direction of incoming particles (velocity of the air relative to the satellite, body frame)."""
        self.particle_velocity_vector_b = np.asarray(v_particle_body, float)
        self.project_panels()

    def update_bounding_box(self):
        """Recompute shadow-plane bounding extents from current panel vertices."""
        geom_to_vertex = np.array(self.panel_vertices).reshape(-1, 3) - self.geometric_center
        self.max_dist_from_geom_center = np.max(np.linalg.norm(geom_to_vertex, axis=1))
        self.max_dist_from_long_axis = np.max(np.linalg.norm(geom_to_vertex[:, 1:3], axis=1))

    ###### Make panels moveable during the simulation if wanted ######
    @property
    def panel_angles(self):
        return self._panel_angles

    @panel_angles.setter
    def panel_angles(self, new_panel_angles):
        """Update panel angles in CubeSat object, and recompute all dependent properties."""
        self._panel_angles = np.deg2rad(new_panel_angles)
        self.create_rear_panels()
        self.calc_geometric_center()
        self.update_bounding_box()
        if self.autocalc_com:
            self.calculate_com()
        self.project_panels()
        self.calculate_inertia()

    def get_inertia(self):
        return self._inertia
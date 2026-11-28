"""FR3 rigid dynamics and a fixed, open-loop Cartesian waypoint experiment."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parent / "assets"
HOME = np.array([0., -.3, 0., -2.2, 0., 1.9, np.pi/4, .037, .037])


class Franka:
    def __init__(self):
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        urdf = ASSETS / "fr3_hand.urdf"
        builder.add_urdf(str(urdf), floating=False, enable_self_collisions=False, joint_damping_mode="passive")
        builder.joint_q[:] = HOME
        builder.joint_target_q[:] = HOME
        builder.joint_target_ke[:] = [3500.]*7 + [220.]*2
        builder.joint_target_kd[:] = [100.]*7 + [4.]*2
        builder.joint_armature[:] = [.2]*7 + [.08]*2
        builder.custom_attributes["mujoco:gravcomp"].values = {i: 1. for i in range(builder.body_count)}
        self.model = builder.finalize(device="cpu")
        self.solver = newton.solvers.SolverMuJoCo(self.model, use_mujoco_cpu=True, disable_contacts=True)
        self.state, self.scratch = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.ids = [self.model.body_label.index("fr3/fr3_"+s+"finger") for s in ("left", "right")]
        self.local_com = self.model.body_com.numpy()[self.ids].copy()
        xml = ET.parse(urdf)
        pads = [xml.find(f"link[@name='fr3_{s}finger']").findall("collision")[-1] for s in ("left", "right")]
        self.offset = np.array([np.fromstring(p.find("origin").get("xyz"), sep=" ") for p in pads])
        self.half = np.array([np.fromstring(p.find("geometry/box").get("size"), sep=" ")/2 for p in pads])
        self.ik_data = mujoco.MjData(self.solver.mj_model)
        self.tcp = self.solver.mj_model.body("fr3_fr3_hand_tcp").id
        self.wrenches = np.zeros((self.model.body_count, 6), dtype=np.float32)

    def ik(self, xyz, initial):
        model, data = self.solver.mj_model, self.ik_data
        down = Rotation.from_euler("x", np.pi)
        def error(q):
            data.qpos[:7] = q
            mujoco.mj_kinematics(model, data)
            actual = Rotation.from_matrix(data.xmat[self.tcp].reshape(3,3))
            return np.r_[data.xpos[self.tcp] - xyz, .25*(down.inv()*actual).as_rotvec(), .0003*(q-initial)]
        bounds = model.jnt_range[:7].T
        q = least_squares(error, initial, bounds=bounds, max_nfev=100, gtol=1e-10).x
        if np.linalg.norm(error(q)[:3]) > .0002:
            raise ValueError(f"Unreachable TCP waypoint {xyz}")
        return q

    def initialize(self, q):
        self.model.joint_q.assign(q)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.state.joint_q.assign(q)
        self.state.joint_qd.zero_()

    def pads(self):
        poses = self.state.body_q.numpy()[self.ids]
        twist = self.state.body_qd.numpy()[self.ids].astype(float)
        rotation = Rotation.from_quat(poses[:,3:]).as_matrix()
        com = poses[:,:3] + np.einsum("nij,nj->ni", rotation, self.local_com)
        center = poses[:,:3] + np.einsum("nij,nj->ni", rotation, self.offset)
        return center, rotation, com, twist

    def step(self, target, reaction, dt):
        self.state.clear_forces()
        self.wrenches[self.ids] = reaction
        self.state.body_f.assign(self.wrenches)
        self.control.joint_target_q.assign(target)
        self.solver.step(self.state, self.scratch, self.control, None, dt)
        self.state, self.scratch = self.scratch, self.state


def trajectory(arm, start, goal, lift):
    up = np.array([0., 0., lift])
    via = [start+up, start, start+up, goal+up, goal]
    poses = []
    q = HOME[:7]
    for p in via:
        q = arm.ik(p, q)
        poses.append(q.copy())
    # Waypoints specify actuator targets only. Both fingers and the arm retain inertia.
    commands = [(0.,0,.037),(.25,0,.037),(.90,1,.037),(1.35,1,.005),(1.55,1,.005),
                (2.30,2,.005),(2.60,2,.005),(3.50,3,.005),(4.15,4,.005),
                (4.45,4,.037),(5.05,3,.037),(5.45,3,.037)]
    return np.array([t for t,_,_ in commands]), np.array([np.r_[poses[i], g, g] for _,i,g in commands])


def target_at(t, times, joints):
    index = np.clip(np.searchsorted(times,t)-1, 0, len(times)-2)
    s = np.clip((t-times[index])/(times[index+1]-times[index]),0.,1.)
    s = s*s*(3.-2.*s)
    return (1.-s)*joints[index]+s*joints[index+1]

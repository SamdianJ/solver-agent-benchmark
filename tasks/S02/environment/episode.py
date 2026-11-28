"""Replay the deterministic grasp, transfer and release. CGS/SI conversion is never implicit."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from arm import ASSETS, Franka, trajectory, target_at
from coupling import Coupler


def run(args):
    cloud = np.loadtxt(args.cloud, delimiter=",", skiprows=1, ndmin=2)
    if cloud.shape[1] != 3 or len(cloud)<4 or not np.isfinite(cloud).all():
        raise ValueError("Expected finite metre XYZ volume points")
    cloud -= cloud.mean(axis=0)
    distances = cKDTree(cloud).query(cloud,k=2)[0][:,1]
    radius = .5*np.median(distances)
    if radius <= 0 or np.min(distances) <= 0:
        raise ValueError("Duplicate cloud points")
    table = .27
    start = np.array([.465, 0., table+radius-cloud[:,2].min()])
    goal = start+np.array([args.dx,args.dy,0.])
    rest = cloud+start
    soft = Coupler(rest.copy(),args.mass,args.compliance,args.friction)
    arm = Franka()
    times, commands = trajectory(arm,start,goal,.095)
    arm.initialize(commands[0])
    # Reference graph is fixed by the evaluator irrespective of the candidate's representation.
    edges = cKDTree(rest).query_pairs(3.64*radius,output_type="ndarray")
    lengths = np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    positions, joints, centers_log, contacts_log, wrench_log, load_log, balance_log = [],[],[],[],[],[],[]
    steps = round(times[-1]/args.dt)
    clock = np.arange(steps+1)*args.dt
    for i,t in enumerate(clock):
        center,rotation,com,twist = arm.pads()
        positions.append(soft.x.copy())
        joints.append(arm.state.joint_q.numpy().copy())
        centers_log.append(center.copy())
        if i == steps:
            break
        wrench, counts, force = soft.step(table,center,rotation,com,twist,arm.half,args.dt)
        if args.mode == "one-way":
            wrench = np.zeros_like(wrench)
        # Positive projection along each finger's local +y is an opening load on its slider.
        load_log.append(np.einsum("ij,ij->i",wrench[:,:3],rotation[:,:,1]))
        balance_log.append(np.linalg.norm(force+wrench[:,:3].sum(axis=0)))
        wrench_log.append(wrench.copy())
        contacts_log.append(counts.copy())
        action = target_at(t+args.dt,times,commands)
        if args.mode == "open":
            action[7:] = .037
        arm.step(action,wrench,args.dt)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,t=clock,points=np.array(positions,dtype=np.float32),joints=joints,
                        pads=centers_log,contacts=contacts_log,wrench=wrench_log,opening_force=load_log,
                        force_residual=balance_log,rest=rest,edges=edges,lengths=lengths,radius=radius,
                        table=table,goal=goal,mode=args.mode,mass=args.mass,friction=args.friction)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cloud",type=Path,default=ASSETS/"block.csv")
    p.add_argument("--out",type=Path,default=Path("episode.npz"))
    p.add_argument("--dt",type=float,default=.002)
    p.add_argument("--mass",type=float,default=.045)
    p.add_argument("--compliance",type=float,default=.002)
    p.add_argument("--friction",type=float,default=.8)
    p.add_argument("--dx",type=float,default=.11)
    p.add_argument("--dy",type=float,default=.035)
    p.add_argument("--mode",choices=["coupled","one-way","open"],default="coupled")
    run(p.parse_args())

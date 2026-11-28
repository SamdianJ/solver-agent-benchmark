"""Render measured point/finger motion and an FR3 kinematic overview from an S02 trace."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon
from scipy.spatial.transform import Rotation

source, destination = map(Path,sys.argv[1:])
asset = Path(__file__).resolve().parents[1]/"tasks/S02/environment/assets/fr3_hand.urdf"
urdf = ET.parse(asset)
joints=[]
for j in urdf.findall("joint"):
    origin=j.find("origin")
    vec=lambda node,k: np.fromstring(node.get(k,"0 0 0"),sep=" ")
    tf=np.eye(4)
    tf[:3,3]=vec(origin,"xyz")
    tf[:3,:3]=Rotation.from_euler("xyz",vec(origin,"rpy")).as_matrix()
    joints.append((j.find("parent").get("link"),j.find("child").get("link"),j.get("type"),
                   tf,vec(j.find("axis"),"xyz") if j.find("axis") is not None else None))
half=np.array([.0175,.0152,.0185])/2
corners=np.array([[xx,yy,zz] for xx in (-1,1) for yy in (-1,1) for zz in (-1,1)])*half

def geometry(q):
    frames={"base":np.eye(4)}
    idx=0
    for parent,child,kind,tf,axis in joints:
        motion=np.eye(4)
        if kind=="revolute":
            motion[:3,:3]=Rotation.from_rotvec(axis*q[idx]).as_matrix()
            idx+=1
        elif kind=="prismatic":
            motion[:3,3]=axis*q[idx]
            idx+=1
        frames[child]=frames[parent]@tf@motion
    chain=np.array([frames[f"fr3_link{i}"][:3,3] for i in range(9)]+[frames["fr3_hand"][:3,3]])
    rotations=[frames[f"fr3_{s}finger"][:3,:3] for s in ("left","right")]
    return chain,rotations

from scipy.spatial import ConvexHull
with np.load(source,allow_pickle=False) as trace:
    t,q,points,pads=(trace[k] for k in ("t","joints","points","pads"))
    goal, table=trace["goal"],float(trace["table"])
    fig,axes=plt.subplots(1,2,figsize=(10,4),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.08,right=.98,bottom=.16,top=.78,wspace=.3)
    fig.suptitle("S02   |   FR3 grasp and release",x=.08,y=.98,ha="left",size=16,weight="bold")
    phase=fig.text(.08,.845,"",fontsize=10)
    ax,zoom=axes
    for p in axes:
        p.set_aspect("equal"); p.spines[["top","right"]].set_visible(False)
    ax.set(xlim=(-.20,.69),ylim=(-.03,.78),xlabel="World x (m)",ylabel="World z (m)",title="Arm and payload · side view")
    ax.fill_between([.35,.69],0,table,color="#e6ded0")
    arm,=ax.plot([],[],color="#455565",lw=5,marker="o",ms=5)
    fingers=[ax.plot([],[],color="#64798c",lw=4)[0] for _ in range(2)]
    body=ax.scatter([],[],s=7,color="#178176",zorder=4)
    ax.plot(goal[0],goal[2],"x",c="#ae4125",ms=8)
    zoom.set(xlim=(-55,55),ylim=(-3,140),xlabel="y relative to gripper centre (mm)",
             ylabel="Height above table (mm)",title="Points and finger pads · front view")
    zoom.axhline(0,color="#987f60",lw=1)
    particles=zoom.scatter([],[],s=25,color="#178176",edgecolors="white",linewidths=.4,zorder=4)
    boxes=[zoom.add_patch(Polygon(np.zeros((4,2)),facecolor="#536a80",alpha=.76)) for _ in range(2)]
    goal_marker,=zoom.plot([],[],"x",c="#ae4125",ms=8)
    writer=FFMpegWriter(fps=18,codec="libx264",extra_args=["-pix_fmt","yuv420p","-crf","22"])
    with writer.saving(fig,str(destination),dpi=110):
        for i in np.linspace(0,len(t)-1,99).astype(int):
            cloud=points[i]
            chain,rotations=geometry(q[i])
            arm.set_data(chain[:,0],chain[:,2]);body.set_offsets(cloud[:,[0,2]])
            for j,line in enumerate(fingers):
                origin=pads[i,j]-rotations[j]@np.array([0.,.00758,.04525])
                pieces=np.array([chain[-1],origin,pads[i,j]])
                line.set_data(pieces[:,0],pieces[:,2])
            mid=pads[i,:,1].mean()
            project=lambda p: (p[:,[1,2]]-[mid,table])*1000
            particles.set_offsets(project(cloud))
            for j,box in enumerate(boxes):
                hull=project(corners@rotations[j].T+pads[i,j])
                box.set_xy(hull[ConvexHull(hull).vertices])
            goal_marker.set_data([(goal[1]-mid)*1000],[(goal[2]-table)*1000])
            name=next(s for until,s in [(.9,"Approach"),(1.55,"Close"),(2.6,"Lift"),(3.5,"Transfer"),
                                         (4.15,"Lower"),(4.45,"Open"),(6.,"Retract")] if t[i]<until)
            phase.set_text(f"{name}     {t[i]:.2f} s     |     Measured finger opening {1000*q[i,7:].sum():.1f} mm")
            writer.grab_frame()
    plt.close(fig)

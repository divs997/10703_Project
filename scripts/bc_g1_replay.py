"""Replay HW6's prescribed poses with MuJoCo forward kinematics at their native rate."""
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT.parent/'10703HW/10703_HW6/src/assets'


def main():
    model = mujoco.MjModel.from_xml_path(str(ASSETS/'robots/unitree_g1/xmls/g1.xml'))
    data = mujoco.MjData(model)
    clip = np.load(ASSETS/'motions/g1/dance1_short.npz')
    fps = float(clip['fps'].item())
    target = ROOT/'runs/bc_exploration/G1_reference.mp4'
    target.parent.mkdir(parents=True, exist_ok=True)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 130, -8, 3
    camera.lookat[:] = clip['body_pos_w'][:,0].mean(axis=0)
    errors = []
    with mujoco.Renderer(model, 320, 384) as renderer:
        with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                               '-s','384x320','-r',str(fps),'-i','-','-c:v','libx264','-pix_fmt',
                               'yuv420p',str(target)], stdin=subprocess.PIPE) as video:
            for i, joints in enumerate(clip['joint_pos']):
                data.qpos[:] = np.r_[clip['body_pos_w'][i,0], clip['body_quat_w'][i,0], joints]
                mujoco.mj_forward(model, data)
                errors.append(np.linalg.norm(data.xpos[1:] - clip['body_pos_w'][i], axis=-1))
                renderer.update_scene(data, camera=camera)
                video.stdin.write(renderer.render().tobytes())
            video.stdin.close()
            if video.wait():
                raise RuntimeError('G1 video encoding failed')
    result = dict(frames=len(errors), fps=fps, bodies=model.nbody-1, joint_angles=model.nq-7,
                  max_position_difference_m=float(np.max(errors)), mujoco=mujoco.__version__)
    assert result['max_position_difference_m'] < 1e-5
    (ROOT/'reports/bc_exploration/g1.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

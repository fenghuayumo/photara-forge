"""Print the recorded fixed transform for a robot link from a ROS 2 MCAP.

Example: python inspect_mount.py recording.mcap --parent torso_link --child d435_link
Requires mcap, mcap-ros2-support and scipy. Translation is in the parent frame.
"""

import argparse

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from scipy.spatial.transform import Rotation


def fixed_transform(path, parent, child):
    with open(path, "rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, _, _, message in reader.iter_decoded_messages(topics=["/tf_static"]):
            for item in message.transforms:
                if (item.header.frame_id, item.child_frame_id) == (parent, child):
                    return item.transform
    raise ValueError(f"No static transform from {parent} to {child} in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcap")
    parser.add_argument("--parent", default="torso_link")
    parser.add_argument("--child", default="d435_link")
    args = parser.parse_args()
    mount = fixed_transform(args.mcap, args.parent, args.child)
    t, q = mount.translation, mount.rotation
    angles = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz", degrees=True)
    print(f"{args.parent} -> {args.child}")
    print("xyz (m):", t.x, t.y, t.z)
    print("roll, pitch, yaw (deg):", *angles)

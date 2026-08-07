import copy
import xml.etree.ElementTree as ET
from pathlib import Path

robot_dir = Path("unitree_mujoco/unitree_robots/g1")
source_file = robot_dir / "g1_29dof.xml"
output_file = robot_dir / "g1_gripper.xml"

tree = ET.parse(source_file)
root = tree.getroot()

# Fix the pelvis to the world by removing the free-floating base joint.
for joint in root.findall(".//joint"):
    if joint.get("name") == "floating_base_joint":
        parent = None
        for element in root.iter():
            if joint in list(element):
                parent = element
                break
        if parent is not None:
            parent.remove(joint)
        break

# Find the right wrist body.
wrist = root.find(".//body[@name='right_wrist_yaw_link']")
if wrist is None:
    raise RuntimeError("Could not find right_wrist_yaw_link")

# Add a simple two-finger parallel gripper.
gripper_base = ET.Element(
    "body",
    {
        "name": "gripper_base",
        "pos": "0.07 0 0",
    },
)

ET.SubElement(
    gripper_base,
    "geom",
    {
        "name": "gripper_base_geom",
        "type": "box",
        "size": "0.025 0.035 0.025",
        "rgba": "0.15 0.15 0.15 1",
        "contype": "1",
        "conaffinity": "1",
    },
)

left_finger = ET.SubElement(
    gripper_base,
    "body",
    {
        "name": "left_gripper_finger",
        "pos": "0 0.035 0",
    },
)

ET.SubElement(
    left_finger,
    "joint",
    {
        "name": "left_gripper_joint",
        "type": "slide",
        "axis": "0 -1 0",
        "range": "0 0.035",
        "damping": "5",
    },
)

ET.SubElement(
    left_finger,
    "geom",
    {
        "name": "left_gripper_pad",
        "type": "box",
        "pos": "0.035 0 0",
        "size": "0.035 0.008 0.015",
        "rgba": "0.8 0.2 0.2 1",
        "friction": "1.2 0.01 0.01",
    },
)

right_finger = ET.SubElement(
    gripper_base,
    "body",
    {
        "name": "right_gripper_finger",
        "pos": "0 -0.035 0",
    },
)

ET.SubElement(
    right_finger,
    "joint",
    {
        "name": "right_gripper_joint",
        "type": "slide",
        "axis": "0 1 0",
        "range": "0 0.035",
        "damping": "5",
    },
)

ET.SubElement(
    right_finger,
    "geom",
    {
        "name": "right_gripper_pad",
        "type": "box",
        "pos": "0.035 0 0",
        "size": "0.035 0.008 0.015",
        "rgba": "0.2 0.3 0.9 1",
        "friction": "1.2 0.01 0.01",
    },
)

wrist.append(gripper_base)

# Replace torque motors with position actuators.
actuator_section = root.find("actuator")
if actuator_section is None:
    raise RuntimeError("Could not find actuator section")

for motor in list(actuator_section.findall("motor")):
    name = motor.get("name")
    joint = motor.get("joint")
    ctrlrange = motor.get("ctrlrange")

    position = ET.Element(
        "position",
        {
            "name": name,
            "joint": joint,
            "ctrlrange": ctrlrange,
            "kp": "80",
            "kv": "8",
        },
    )

    index = list(actuator_section).index(motor)
    actuator_section.remove(motor)
    actuator_section.insert(index, position)

# Add position actuators for the gripper fingers.
ET.SubElement(
    actuator_section,
    "position",
    {
        "name": "left_gripper",
        "joint": "left_gripper_joint",
        "ctrlrange": "0 0.035",
        "kp": "200",
        "kv": "20",
    },
)

ET.SubElement(
    actuator_section,
    "position",
    {
        "name": "right_gripper",
        "joint": "right_gripper_joint",
        "ctrlrange": "0 0.035",
        "kp": "200",
        "kv": "20",
    },
)

ET.indent(tree, space="  ")
tree.write(output_file, encoding="utf-8", xml_declaration=True)

print(f"Created {output_file}")

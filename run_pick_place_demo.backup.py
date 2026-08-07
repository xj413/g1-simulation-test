cd ~/g1-mujoco
source .venv/bin/activate

cat > run_pick_place_demo.py <<'PY'
import time
import mujoco
import mujoco.viewer

MODEL_PATH = "unitree_mujoco/unitree_robots/g1/scene_grasp_table.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

DT = model.opt.timestep

# Gripper targets for the current model.
# 0.000 = open
# 0.021 = closed enough to grip the cylinder
OPEN = 0.000
CLOSED = 0.021


def joint_qpos_address(joint_name):
    joint_id = model.joint(joint_name).id
    return model.jnt_qposadr[joint_id]


def actuator_id(actuator_name):
    return model.actuator(actuator_name).id


def set_joint_position(joint_name, value):
    data.qpos[joint_qpos_address(joint_name)] = value


def get_joint_position(joint_name):
    return data.qpos[joint_qpos_address(joint_name)]


# Existing actuator names from Unitree's G1 XML.
ACTUATORS = {
    "left_hip_pitch_joint": "left_hip_pitch",
    "left_hip_roll_joint": "left_hip_roll",
    "left_hip_yaw_joint": "left_hip_yaw",
    "left_knee_joint": "left_knee",
    "left_ankle_pitch_joint": "left_ankle_pitch",
    "left_ankle_roll_joint": "left_ankle_roll",

    "right_hip_pitch_joint": "right_hip_pitch",
    "right_hip_roll_joint": "right_hip_roll",
    "right_hip_yaw_joint": "right_hip_yaw",
    "right_knee_joint": "right_knee",
    "right_ankle_pitch_joint": "right_ankle_pitch",
    "right_ankle_roll_joint": "right_ankle_roll",

    "waist_yaw_joint": "waist_yaw",
    "waist_roll_joint": "waist_roll",
    "waist_pitch_joint": "waist_pitch",

    "right_shoulder_pitch_joint": "right_shoulder_pitch",
    "right_shoulder_roll_joint": "right_shoulder_roll",
    "right_shoulder_yaw_joint": "right_shoulder_yaw",
    "right_elbow_joint": "right_elbow",
    "right_wrist_roll_joint": "right_wrist_roll",
    "right_wrist_pitch_joint": "right_wrist_pitch",
    "right_wrist_yaw_joint": "right_wrist_yaw",
}


def set_actuator_target(joint_name, value):
    name = ACTUATORS[joint_name]
    data.ctrl[actuator_id(name)] = value


def hold_current_robot_pose():
    """
    Make every robot actuator hold its current joint position.
    """
    for aid in range(model.nu):
        joint_id = model.actuator_trnid[aid, 0]

        if joint_id >= 0:
            qpos_address = model.jnt_qposadr[joint_id]
            data.ctrl[aid] = data.qpos[qpos_address]


def set_gripper(value):
    data.ctrl[actuator_id("left_gripper")] = value
    data.ctrl[actuator_id("right_gripper")] = value


def step_for(viewer, seconds):
    steps = int(seconds / DT)

    for _ in range(steps):
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(DT)


def move_gripper(viewer, target, seconds):
    left_id = actuator_id("left_gripper")
    right_id = actuator_id("right_gripper")

    start = data.ctrl[left_id]
    steps = max(1, int(seconds / DT))

    for i in range(steps):
        alpha = (i + 1) / steps
        value = start + alpha * (target - start)

        data.ctrl[left_id] = value
        data.ctrl[right_id] = value

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(DT)

    print(
        "Gripper joints:",
        f"left={get_joint_position('left_gripper_joint'):.4f}",
        f"right={get_joint_position('right_gripper_joint'):.4f}",
    )


def move_arm(viewer, target_pose, seconds):
    """
    Smoothly move the right arm to a target pose while keeping all
    non-target robot joints under position control.
    """
    start_pose = {}

    for joint_name in target_pose:
        start_pose[joint_name] = get_joint_position(joint_name)

    steps = max(1, int(seconds / DT))

    for i in range(steps):
        alpha = (i + 1) / steps

        for joint_name, target_value in target_pose.items():
            current_value = (
                (1.0 - alpha) * start_pose[joint_name]
                + alpha * target_value
            )

            set_actuator_target(joint_name, current_value)

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(DT)


def print_object_position():
    body_id = model.body("target_cylinder").id
    x, y, z = data.xpos[body_id]
    print(f"Cylinder position: x={x:.3f}, y={y:.3f}, z={z:.3f}")


# Initial fixed-base standing pose.
standing_pose = {
    "left_hip_pitch_joint": -0.15,
    "left_hip_roll_joint": 0.00,
    "left_hip_yaw_joint": 0.00,
    "left_knee_joint": 0.30,
    "left_ankle_pitch_joint": -0.15,
    "left_ankle_roll_joint": 0.00,

    "right_hip_pitch_joint": -0.15,
    "right_hip_roll_joint": 0.00,
    "right_hip_yaw_joint": 0.00,
    "right_knee_joint": 0.30,
    "right_ankle_pitch_joint": -0.15,
    "right_ankle_roll_joint": 0.00,

    "waist_yaw_joint": 0.00,
    "waist_roll_joint": 0.00,
    "waist_pitch_joint": 0.00,
}


# Starting right-arm pose.
home_arm = {
    "right_shoulder_pitch_joint": -0.28,
    "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 0.72,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": -0.22,
    "right_wrist_yaw_joint": 0.00,
}


# A raised pose used after gripping.
lift_arm = {
    "right_shoulder_pitch_joint": -0.55,
    "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 0.45,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": -0.10,
    "right_wrist_yaw_joint": 0.00,
}


# A placement pose. This moves the hand back down and slightly sideways.
place_arm = {
    "right_shoulder_pitch_joint": -0.20,
    "right_shoulder_roll_joint": -0.35,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 0.80,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": -0.20,
    "right_wrist_yaw_joint": 0.00,
}


# Set initial robot joints.
for joint_name, value in {**standing_pose, **home_arm}.items():
    set_joint_position(joint_name, value)

mujoco.mj_forward(model, data)

# Make all robot joints hold their initial positions.
hold_current_robot_pose()

# Put the gripper open initially.
set_gripper(OPEN)

# Identify the cylinder and the two finger pads.
left_pad_id = model.geom("left_gripper_pad").id
right_pad_id = model.geom("right_gripper_pad").id

cylinder_body_id = model.body("target_cylinder").id
cylinder_joint_id = model.body_jntadr[cylinder_body_id]
cylinder_qpos_address = model.jnt_qposadr[cylinder_joint_id]

# Place the cylinder between the pads.
left_pad_position = data.geom_xpos[left_pad_id].copy()
right_pad_position = data.geom_xpos[right_pad_id].copy()

cylinder_position = 0.5 * (
    left_pad_position + right_pad_position
)

# Put the cylinder slightly lower so it rests against the table
# after the grasp test.
cylinder_position[2] -= 0.005

data.qpos[
    cylinder_qpos_address:cylinder_qpos_address + 3
] = cylinder_position

# Identity orientation for the free cylinder joint.
data.qpos[
    cylinder_qpos_address + 3:cylinder_qpos_address + 7
] = [1, 0, 0, 0]

data.qvel[:] = 0.0
mujoco.mj_forward(model, data)

print("Starting 60-second pick-and-place demo")
print_object_position()


with mujoco.viewer.launch_passive(model, data) as viewer:
    # Phase 1: open and show the initial scene.
    model.opt.gravity[:] = [0, 0, 0]
    set_gripper(OPEN)

    print("0-5 seconds: gripper open")
    step_for(viewer, 5.0)

    # Phase 2: close around cylinder.
    print("5-12 seconds: closing gripper")
    move_gripper(viewer, CLOSED, 7.0)

    print("Cylinder after closing:")
    print_object_position()

    # Let contact settle with gravity disabled.
    print("12-15 seconds: contact settling")
    step_for(viewer, 3.0)

    # Phase 3: enable gravity and lift.
    model.opt.gravity[:] = [0, 0, -9.81]

    print("15-30 seconds: lifting cylinder")
    move_arm(viewer, lift_arm, 15.0)

    print("Cylinder after lift:")
    print_object_position()

    # Phase 4: move to placement location.
    print("30-45 seconds: moving to placement pose")
    move_arm(viewer, place_arm, 15.0)

    # Phase 5: release.
    print("45-52 seconds: opening gripper")
    move_gripper(viewer, OPEN, 7.0)

    print("Cylinder after release:")
    print_object_position()

    # Phase 6: leave the result visible.
    print("52-60 seconds: showing final result")
    step_for(viewer, 8.0)

    print("Demo complete.")
    print("Close the viewer window to exit.")

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(DT)

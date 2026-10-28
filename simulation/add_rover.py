
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORLD_FILE = ROOT / "worlds" / "agricultural_field.wbt"

if not WORLD_FILE.exists():
    raise FileNotFoundError(f"World file not found: {WORLD_FILE}")

world = WORLD_FILE.read_text(encoding="utf-8")

if 'name "Agricultural_Rover"' in world:
    print("Agricultural rover already exists in the world.")
    raise SystemExit(0)

rover = r'''
# Four-wheel agricultural rover
Robot {
  translation -4 0.22 4
  name "Agricultural_Rover"
  controller "agricultural_rover"
  children [
    # Chassis
    Shape {
      appearance PBRAppearance {
        baseColor 0.15 0.25 0.32
        roughness 0.7
      }
      geometry Box {
        size 0.8 0.25 0.55
      }
    }

    # Front-left wheel
    HingeJoint {
      jointParameters HingeJointParameters {
        axis 0 0 1
        anchor -0.25 -0.08 0.32
      }
      device [
        RotationalMotor {
          name "front_left_wheel"
          maxVelocity 10
        }
      ]
      endPoint Solid {
        translation -0.25 -0.08 0.32
        rotation 1 0 0 1.5708
        children [
          Shape {
            appearance PBRAppearance {
              baseColor 0.08 0.08 0.08
            }
            geometry Cylinder {
              radius 0.16
              height 0.10
            }
          }
        ]
        name "front_left_wheel_link"
        boundingObject Cylinder {
          radius 0.16
          height 0.10
        }
        physics Physics {}
      }
    }

    # Front-right wheel
    HingeJoint {
      jointParameters HingeJointParameters {
        axis 0 0 1
        anchor -0.25 -0.08 -0.32
      }
      device [
        RotationalMotor {
          name "front_right_wheel"
          maxVelocity 10
        }
      ]
      endPoint Solid {
        translation -0.25 -0.08 -0.32
        rotation 1 0 0 1.5708
        children [
          Shape {
            appearance PBRAppearance {
              baseColor 0.08 0.08 0.08
            }
            geometry Cylinder {
              radius 0.16
              height 0.10
            }
          }
        ]
        name "front_right_wheel_link"
        boundingObject Cylinder {
          radius 0.16
          height 0.10
        }
        physics Physics {}
      }
    }

    # Rear-left wheel
    HingeJoint {
      jointParameters HingeJointParameters {
        axis 0 0 1
        anchor 0.25 -0.08 0.32
      }
      device [
        RotationalMotor {
          name "rear_left_wheel"
          maxVelocity 10
        }
      ]
      endPoint Solid {
        translation 0.25 -0.08 0.32
        rotation 1 0 0 1.5708
        children [
          Shape {
            appearance PBRAppearance {
              baseColor 0.08 0.08 0.08
            }
            geometry Cylinder {
              radius 0.16
              height 0.10
            }
          }
        ]
        name "rear_left_wheel_link"
        boundingObject Cylinder {
          radius 0.16
          height 0.10
        }
        physics Physics {}
      }
    }

    # Rear-right wheel
    HingeJoint {
      jointParameters HingeJointParameters {
        axis 0 0 1
        anchor 0.25 -0.08 -0.32
      }
      device [
        RotationalMotor {
          name "rear_right_wheel"
          maxVelocity 10
        }
      ]
      endPoint Solid {
        translation 0.25 -0.08 -0.32
        rotation 1 0 0 1.5708
        children [
          Shape {
            appearance PBRAppearance {
              baseColor 0.08 0.08 0.08
            }
            geometry Cylinder {
              radius 0.16
              height 0.10
            }
          }
        ]
        name "rear_right_wheel_link"
        boundingObject Cylinder {
          radius 0.16
          height 0.10
        }
        physics Physics {}
      }
    }

    # Camera for future crop/weed perception
    Camera {
      translation -0.42 0.02 0
      name "weed_camera"
      width 320
      height 240
      fieldOfView 1.0
    }
  ]

  boundingObject Box {
    size 0.8 0.25 0.55
  }
  physics Physics {
    mass 8
  }
}
'''

WORLD_FILE.write_text(
    world.rstrip() + "\n\n" + rover.strip() + "\n",
    encoding="utf-8"
)

print("Agricultural rover added successfully.")
print(f"Updated world: {WORLD_FILE}")
print("Four wheel motors and camera added.")
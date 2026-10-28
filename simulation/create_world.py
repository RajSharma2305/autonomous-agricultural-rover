
from pathlib import Path

# =========================================================
# AUTONOMOUS AGRICULTURAL ROVER
# Webots R2025a - Agricultural Field Generator
# =========================================================

# 1. Paths
ROOT = Path(__file__).resolve().parent
WORLDS_DIR = ROOT / "worlds"
WORLDS_DIR.mkdir(parents=True, exist_ok=True)

WORLD_FILE = WORLDS_DIR / "agricultural_field.wbt"

# 2. World settings and TOP-DOWN camera
lines = [
    "#VRML_SIM R2025a utf8",
    "",
    "WorldInfo {",
    "  basicTimeStep 32",
    '  title "Autonomous Agricultural Rover Field"',
    "}",
    "",
    # Camera looks vertically down the negative Y direction.
    # Rotation about X by -pi/2 makes camera up align with +Z.
    "Viewpoint {",
    "  position 0 18 0",
    "  orientation 1 0 0 -1.5707963",
    "  fieldOfView 0.9",
    "  near 0.1",
    "  far 100",
    "}",
    "",
    "Background {",
    "  skyColor [ 0.65 0.80 0.95 ]",
    "}",
    "",
    "DirectionalLight {",
    "  direction -0.4 -1 -0.3",
    "  intensity 1",
    "  castShadows TRUE",
    "}",
    "",
    # 3. Soil floor
    "Solid {",
    "  translation 0 -0.08 0",
    '  name "Soil_Field"',
    "  children [",
    "    Shape {",
    "      appearance PBRAppearance {",
    "        baseColor 0.42 0.28 0.14",
    "        roughness 1",
    "      }",
    "      geometry Box {",
    "        size 12 0.1 12",
    "      }",
    "    }",
    "  ]",
    "  boundingObject Box {",
    "    size 12 0.1 12",
    "  }",
    "}",
    "",
]

# 4. Six crop rows, ten plants per row
plant_count = 0

for row in range(6):
    z = -4.0 + row * 1.5

    for plant in range(10):
        x = -4.5 + plant * 1.0
        name = f"Crop_Row_{row + 1}_Plant_{plant + 1}"
        plant_count += 1

        lines.extend([
            "Solid {",
            f"  translation {x:.2f} 0.15 {z:.2f}",
            f'  name "{name}"',
            "  children [",
            "    Shape {",
            "      appearance PBRAppearance {",
            "        baseColor 0.12 0.55 0.08",
            "        roughness 1",
            "      }",
            "      geometry Cylinder {",
            "        radius 0.13",
            "        height 0.3",
            "      }",
            "    }",
            "  ]",
            "}",
            "",
        ])

# 5. Red obstacle in the middle
lines.extend([
    "Solid {",
    "  translation 0 0.25 0",
    '  name "Field_Obstacle"',
    "  children [",
    "    Shape {",
    "      appearance PBRAppearance {",
    "        baseColor 0.85 0.12 0.08",
    "        roughness 1",
    "      }",
    "      geometry Box {",
    "        size 0.55 0.5 0.55",
    "      }",
    "    }",
    "  ]",
    "  boundingObject Box {",
    "    size 0.55 0.5 0.55",
    "  }",
    "}",
    "",
])

# 6. Save world
WORLD_FILE.write_text("\n".join(lines), encoding="utf-8")

print("=" * 55)
print("AGRICULTURAL FIELD CREATED")
print("=" * 55)
print(f"World file: {WORLD_FILE}")
print("Camera: vertical top-down")
print("Crop rows: 6")
print(f"Total crop plants: {plant_count}")
print("Obstacles: 1")
print("=" * 55)
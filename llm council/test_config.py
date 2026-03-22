import yaml
from pathlib import Path

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("=" * 60)
print("CONFIG VERIFICATION")
print("=" * 60)

# Show council members
print("\n✅ Council Members (Enabled):")
for member in config['council']['members']:
    if member['enabled']:
        print(f"  • {member['name']} ({member['provider']}/{member['model']})")

# Show chairman
chairman = config['council']['chairman']
print(f"\n👑 Chairman: {chairman['name']} ({chairman['provider']}/{chairman['model']})")

# Show presets
print("\n📋 Available Presets:")
for preset_name, preset_data in config['presets'].items():
    print(f"  • {preset_name}: {preset_data['description']}")

# Show active preset
print(f"\n🎯 Active Preset: {config['active_preset']}")

# Show active members from preset
active_preset = config['presets'][config['active_preset']]
print(f"\n🏛️  Active Members ({config['active_preset']}):")
for member_name in active_preset['members']:
    print(f"  • {member_name}")

print("\n" + "=" * 60)
print("✅ Configuration loaded successfully!")
print("=" * 60)
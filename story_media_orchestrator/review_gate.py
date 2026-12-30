"""Content-bound approvals for storyboard and generated assets."""
import hashlib
import json
from pathlib import Path


def fingerprint(manifest, stage):
    data = {'story': manifest.story, 'shots': [
        {'id': s.id, 'text': s.text, 'context': {k: v for k, v in s.scene_context.items()
         if stage != 'storyboard' or k != '_external_image_provenance'}} for s in manifest.shots]}
    if (manifest.supervisor_policy.get("production_automation") or {}).get("enabled"):
        for row, s in zip(data["shots"], manifest.shots):
            row.update(dialogue=s.dialogue_lines, narration=s.narration, characters=s.character_locks,
                       context={k:v for k,v in s.scene_context.items() if not k.startswith("_")})
    if stage == 'assets':
        data['settings'] = [manifest.mode, manifest.tts_source, manifest.image_source,
                            manifest.image_model, manifest.image_size, manifest.video_options]
        data['assets'] = [{
            'id': s.id, 'duration': s.duration, 'subtitle': s.subtitle, 'motion': s.motion, 'transition': s.transition,
            'files': {k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
                      for k, v in sorted(s.assets.items())}}
            for s in manifest.shots]
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def block_unapproved(manifest, root, stage):
    if manifest.approvals.get(stage) == fingerprint(manifest, stage):
        return False
    manifest.status = 'awaiting_storyboard_review' if stage == 'storyboard' else 'awaiting_asset_review'
    manifest.output = None
    manifest.error = None
    manifest.save(Path(root) / 'project.json')
    return True


def approve(manifest):
    stage = {'awaiting_storyboard_review': 'storyboard', 'awaiting_asset_review': 'assets'}.get(manifest.status)
    if stage is None:
        raise ValueError('No project review is pending; run the project first')
    manifest.approvals[stage] = fingerprint(manifest, stage)

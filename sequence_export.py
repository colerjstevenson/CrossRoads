"""Recoverable, incremental PNG sequence exports."""

import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path


def digest_values(value):
    def normalize(item):
        if isinstance(item, float) and item.is_integer():
            return int(item)
        if isinstance(item, dict):
            return {key: normalize(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(value) for value in item]
        return item

    return hashlib.sha256(json.dumps(
        normalize(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")).hexdigest()


def file_digest(path):
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"File changed while it was being read: {path}")
    return digest.hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".write-", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _read_json(path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read render tracking file {path}: {error}") from error


def _key(identity):
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _root(directory):
    return Path(directory) / ".crossroads-renders"


def _sequence_dir(directory, identity):
    return _root(directory) / _key(identity)


def has_tracking(directory, identity):
    state = _sequence_dir(directory, identity)
    return ((state / "manifest.json").exists()
            or (state / "transaction" / "journal.json").exists())


def _frame_name(name, index, frame):
    return f"{name}_shot{index}.{frame:04d}.png"


def _safe_name(name):
    return (isinstance(name, str) and name not in ("", ".", "..")
            and not re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            and re.fullmatch(r".+_shot[0-9]+\.[0-9]{4,}\.png", name, re.IGNORECASE))


def legacy_files(sequence, directory):
    state = _sequence_dir(directory, sequence.id)
    if (state / "manifest.json").exists():
        return []
    journal_path = state / "transaction" / "journal.json"
    if journal_path.exists():
        journal = _read_json(journal_path)
        if (not isinstance(journal, dict) or journal.get("version") != 1
                or not isinstance(journal.get("changes"), list)):
            raise ValueError(f"Invalid render recovery journal: {journal_path}")
        if journal.get("manifest") is not None:
            return []
        names = []
        for change in journal["changes"]:
            if not isinstance(change, dict) or not _safe_name(change.get("old_name")):
                raise ValueError(f"Invalid render recovery journal: {journal_path}")
            if change.get("old") is not None:
                names.append(change["old_name"])
        return sorted(names, key=str.casefold)
    pattern = re.compile(re.escape(sequence.name) + r"_shot[0-9]+\.[0-9]{4,}\.png",
                         re.IGNORECASE)
    return sorted((path.name for path in Path(directory).iterdir()
                   if path.is_file() and pattern.fullmatch(path.name)), key=str.casefold)


@contextlib.contextmanager
def _lock(directory):
    root = _root(directory)
    root.mkdir(exist_ok=True)
    with (root / "lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Another sequence export is using this folder.") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _load_manifest(path, identity):
    if not path.exists():
        return None
    value = _read_json(path)
    if (not isinstance(value, dict) or value.get("version") != 1
            or value.get("sequence_id") != identity
            or not isinstance(value.get("shots"), list)):
        raise ValueError(f"Invalid sequence render metadata: {path}")
    seen_ids, seen_names = set(), set()
    for shot in value["shots"]:
        if (not isinstance(shot, dict) or not isinstance(shot.get("id"), str)
                or shot["id"] in seen_ids or not isinstance(shot.get("fingerprint"), str)
                or not isinstance(shot.get("frames"), list)):
            raise ValueError(f"Invalid sequence render metadata: {path}")
        seen_ids.add(shot["id"])
        for frame in shot["frames"]:
            if (not isinstance(frame, dict) or not _safe_name(frame.get("name"))
                    or not isinstance(frame.get("hash"), str)
                    or frame["name"].casefold() in seen_names):
                raise ValueError(f"Invalid sequence render metadata: {path}")
            seen_names.add(frame["name"].casefold())
    return value


def _recover(directory, state):
    transaction = state / "transaction"
    journal_path = transaction / "journal.json"
    committed = state / "committed.json"
    if committed.exists():
        if transaction.exists():
            shutil.rmtree(transaction)
        committed.unlink()
        return
    if not journal_path.exists():
        if transaction.exists():
            shutil.rmtree(transaction)
        return
    journal = _read_json(journal_path)
    if (not isinstance(journal, dict) or journal.get("version") != 1
            or not isinstance(journal.get("changes"), list)):
        raise ValueError(f"Invalid render recovery journal: {journal_path}")
    for index, change in enumerate(journal["changes"]):
        if (not isinstance(change, dict) or not _safe_name(change.get("name"))
                or not _safe_name(change.get("old_name"))
                or change.get("old") is not None and not isinstance(change["old"], str)
                or change.get("new") is not None and not isinstance(change["new"], str)):
            raise ValueError(f"Invalid render recovery journal: {journal_path}")
        target = directory / change["name"]
        original = directory / change["old_name"]
        backup = transaction / f"{index}.bak"
        current_path = target if target.exists() else original
        if current_path.exists():
            current = file_digest(current_path)
            if not backup.exists() and change["old"] == current:
                continue
            if change["new"] != current:
                raise ValueError(f"Cannot recover export; file was changed externally: {current_path}")
            current_path.unlink()
        if backup.exists():
            if file_digest(backup) != change["old"]:
                raise ValueError(f"Cannot recover export; backup was changed: {backup}")
            os.replace(backup, original)
    manifest = state / "manifest.json"
    if journal.get("manifest") is None:
        if manifest.exists():
            manifest.unlink()
    elif not manifest.exists() or _read_json(manifest) != journal["manifest"]:
        _write_json(manifest, journal["manifest"])
    shutil.rmtree(transaction)


def _commit(directory, state, old_manifest, new_manifest, changes, staged):
    transaction = state / "transaction"
    transaction.mkdir()
    journal = {"version": 1, "manifest": old_manifest, "changes": changes}
    _write_json(transaction / "journal.json", journal)
    try:
        for index, change in enumerate(changes):
            target = directory / change["old_name"]
            if change["old"] is not None:
                if not target.is_file() or file_digest(target) != change["old"]:
                    raise ValueError(f"Output changed during export: {target}")
                os.replace(target, transaction / f"{index}.bak")
            elif target.exists():
                raise ValueError(f"Output appeared during export: {target}")
        for index, change in enumerate(changes):
            if change["new"] is not None:
                target = directory / change["name"]
                if target.exists():
                    raise ValueError(f"Output appeared during export: {target}")
                temporary = transaction / f"{index}.new"
                shutil.copyfile(staged[change["name"]], temporary)
                if file_digest(temporary) != change["new"]:
                    raise ValueError(f"Could not verify output: {target}")
                if os.name == "nt":
                    os.rename(temporary, target)
                else:
                    os.link(temporary, target)
        _write_json(state / "manifest.json", new_manifest)
        _write_json(state / "committed.json", {"version": 1})
    except Exception:
        _recover(directory, state)
        raise
    shutil.rmtree(transaction)
    (state / "committed.json").unlink()


def export(sequence, directory, cancelled, progress, *, fingerprint, renderer,
           frame_count, validate, force=False, confirmed_legacy=()):
    directory = Path(directory)
    if cancelled.is_set():
        return "Cancelled"
    with _lock(directory):
        for candidate in _root(directory).iterdir():
            if candidate.is_dir() and re.fullmatch(r"[0-9a-f]{64}", candidate.name):
                _recover(directory, candidate)
        if (not isinstance(sequence.id, str) or not sequence.id
                or any(not isinstance(shot.id, str) or not shot.id for shot in sequence.shots)
                or len({shot.id for shot in sequence.shots}) != len(sequence.shots)):
            raise ValueError("Sequence and shot IDs must be unique nonempty strings.")
        state = _sequence_dir(directory, sequence.id)
        state.mkdir(exist_ok=True)
        other_frames = set()
        for candidate in _root(directory).iterdir():
            path = candidate / "manifest.json"
            if (candidate == state or not candidate.is_dir()
                    or not re.fullmatch(r"[0-9a-f]{64}", candidate.name)
                    or not path.exists()):
                continue
            metadata = _read_json(path)
            if (not isinstance(metadata, dict) or not isinstance(metadata.get("sequence_id"), str)
                    or _sequence_dir(directory, metadata["sequence_id"]) != candidate):
                raise ValueError(f"Invalid sequence render metadata: {path}")
            other = _load_manifest(path, metadata["sequence_id"])
            if other is None:
                raise ValueError(f"Sequence render metadata disappeared: {path}")
            other_frames.update(frame["name"].casefold()
                                for shot in other["shots"] for frame in shot["frames"])
        manifest_path = state / "manifest.json"
        old = _load_manifest(manifest_path, sequence.id)
        existing_legacy = legacy_files(sequence, directory) if old is None else []
        if any(name.casefold() in other_frames for name in existing_legacy):
            raise ValueError("Existing frames are managed by another sequence in this folder.")
        if existing_legacy != sorted(confirmed_legacy, key=str.casefold):
            if existing_legacy:
                raise ValueError("Existing untracked sequence frames require confirmation:\n"
                                 + "\n".join(existing_legacy))
            if confirmed_legacy:
                raise ValueError("The confirmed existing sequence frames have changed.")
        old_frames = {}
        old_shots = {}
        if old is not None:
            old_shots = {shot["id"]: shot for shot in old["shots"]}
            old_frames = {frame["name"]: frame["hash"]
                          for shot in old["shots"] for frame in shot["frames"]}
        else:
            old_frames = {name: file_digest(directory / name) for name in existing_legacy}
        if any(name.casefold() in other_frames for name in old_frames):
            raise ValueError("Existing frames are managed by another sequence in this folder.")
        observed = {}
        for name, digest in old_frames.items():
            path = directory / name
            observed[name] = file_digest(path) if path.exists() else None
            if observed[name] is not None and observed[name] != digest:
                raise ValueError(f"Managed output was changed externally: {path}")
        validate(sequence)
        signatures = {shot.id: fingerprint(shot.params) for shot in sequence.shots}
        work = state / "work"
        work.mkdir(exist_ok=True)
        shots, staged, warnings = [], {}, []
        processed = reused = rendered = 0
        for index, shot in enumerate(sequence.shots, 1):
            if cancelled.is_set():
                return "Cancelled"
            signature = signatures[shot.id]
            count = frame_count(shot.params)
            prior = old_shots.get(shot.id)
            available = (not force and prior is not None
                         and prior["fingerprint"] == signature
                         and len(prior["frames"]) == count
                         and all((directory / f["name"]).is_file() for f in prior["frames"]))
            shot_dir = work / _key(shot.id) / signature
            work_info = shot_dir / "complete.json"
            saved = _read_json(work_info) if work_info.exists() else None
            if saved is not None and (
                    not isinstance(saved, dict) or saved.get("fingerprint") != signature
                    or not isinstance(saved.get("frames"), list)
                    or len(saved["frames"]) != count
                    or any(not isinstance(digest, str) for digest in saved["frames"])):
                raise ValueError(f"Invalid staged render metadata: {work_info}")
            staged_available = (
                saved is not None and (not force or saved.get("force") is True)
                and all((shot_dir / f"{number}.png").is_file()
                        and file_digest(shot_dir / f"{number}.png") == digest
                        for number, digest in enumerate(saved["frames"], 1)))
            if available:
                hashes = [frame["hash"] for frame in prior["frames"]]
                warning = prior.get("warning", "")
                reused += 1
            elif staged_available:
                hashes = saved["frames"]
                warning = saved.get("warning", "")
                reused += 1
            else:
                shot_dir.mkdir(parents=True, exist_ok=True)
                if work_info.exists():
                    work_info.unlink()
                current = renderer(shot.params)
                hashes = []
                for number, image in enumerate(current, 1):
                    if cancelled.is_set():
                        return "Cancelled"
                    temporary = shot_dir / f"{number}.tmp"
                    image.save(temporary, format="PNG")
                    if cancelled.is_set():
                        return "Cancelled"
                    path = shot_dir / f"{number}.png"
                    os.replace(temporary, path)
                    hashes.append(file_digest(path))
                    processed += 1
                    progress((processed, f"Rendering shot {index}, frame {number}"))
                if len(hashes) != count:
                    raise ValueError(f"Shot {index} produced an unexpected number of frames.")
                warning = current.simulation.visibility_warning or ""
                _write_json(work_info, {"fingerprint": signature, "frames": hashes,
                                        "warning": warning, "force": force})
                rendered += 1
            frames = []
            for number, digest in enumerate(hashes, 1):
                name = _frame_name(sequence.name, index, number)
                frames.append({"name": name, "hash": digest})
                if available:
                    source = directory / prior["frames"][number - 1]["name"]
                    if source.name != name:
                        shot_dir.mkdir(parents=True, exist_ok=True)
                        target = shot_dir / f"{number}.png"
                        shutil.copyfile(source, target)
                        if file_digest(target) != digest:
                            raise ValueError(f"Output changed during export: {source}")
                        staged[name] = target
                else:
                    staged[name] = shot_dir / f"{number}.png"
            if available or staged_available:
                processed += count
                progress((processed, f"Reusing shot {index}"))
            if warning:
                warnings.append(f"Shot {index}: {warning}")
            shots.append({"id": shot.id, "fingerprint": signature,
                          "frames": frames, "warning": warning})
        if cancelled.is_set():
            return "Cancelled"
        if any(fingerprint(shot.params) != signatures[shot.id] for shot in sequence.shots):
            raise ValueError("Render inputs changed during export; retry the sequence.")
        for name, digest in observed.items():
            path = directory / name
            current = file_digest(path) if path.exists() else None
            if current != digest:
                raise ValueError(f"Output changed during export: {path}")
        if cancelled.is_set():
            return "Cancelled"
        desired = {frame["name"]: frame["hash"] for shot in shots for frame in shot["frames"]}
        if any(name.casefold() in other_frames for name in desired):
            raise ValueError("Output filenames are managed by another sequence in this folder.")
        old_names = {name.casefold(): name for name in old_frames}
        new_names = {name.casefold(): name for name in desired}
        target_keys = set(old_names) | set(new_names)
        existing_names = {}
        for path in directory.iterdir():
            key = path.name.casefold()
            if key in target_keys:
                if key in existing_names:
                    raise ValueError(f"Output filenames differ only by case: {path.name}")
                existing_names[key] = path.name
        changes = []
        for key in sorted(target_keys):
            old_name = old_names.get(key)
            name = new_names.get(key, old_name)
            actual = existing_names.get(key)
            before = old_frames.get(old_name)
            if before is not None and actual is None:
                before = None
            after = desired.get(name)
            if before == after and name not in staged and old_name == name:
                continue
            if before is None and actual is not None:
                raise ValueError(f"Refusing to overwrite an untracked file: {directory / name}")
            if after is not None and name not in staged:
                raise ValueError(f"Missing staged output for {name}")
            changes.append({"name": name, "old_name": actual or old_name or name,
                            "old": before, "new": after})
        new = {"version": 1, "sequence_id": sequence.id, "name": sequence.name,
               "shots": shots}
        if cancelled.is_set():
            return "Cancelled"
        progress((processed, f"Committing output ({rendered} rendered, {reused} reused)"))
        _commit(directory, state, old, new, changes, staged)
        shutil.rmtree(work)
        return ("Complete", "\n".join(warnings)) if warnings else "Complete"

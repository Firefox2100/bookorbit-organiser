from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from bookorbit_organiser.acquisition import ArtifactResolutionError, WebDavArtifactSource, _match_key
from bookorbit_organiser.http import HttpError
from bookorbit_organiser.webdav import WebDavResource


class FakeWebDav:
    def __init__(self, resources: dict[str, WebDavResource]):
        self.resources = resources

    def stat(self, path: str) -> WebDavResource:
        if path not in self.resources:
            raise HttpError("not found", 404)
        return self.resources[path]

    def list(self, path: str) -> tuple[WebDavResource, ...]:
        prefix = "/dock/" + path.strip("/") + "/"
        return tuple(resource for resource in self.resources.values() if resource.href.startswith(prefix) and resource.href != prefix)


class AcquisitionTests(unittest.TestCase):
    def test_match_key_preserves_unicode_letters(self) -> None:
        self.assertEqual(_match_key("张学良口述历史 (3392)"), "张学良口述历史")

    def test_resolves_unit_from_filename_suffix_without_listing(self) -> None:
        name = "Synthetic Title - Synthetic Author.epub"
        relative = f"Synthetic Author/{name}"
        remote = WebDavResource("/dock/" + relative, "etag", 100, None, False)
        with tempfile.TemporaryDirectory() as directory:
            source = WebDavArtifactSource(FakeWebDav({relative: remote}), Path(directory))  # type: ignore[arg-type]
            resolved = source.resolve_primary({
                "id": 7,
                "fileName": name,
                "fileSize": 100,
                "format": "epub",
                "unitFiles": [{"fileName": name, "fileSize": 100, "format": "epub", "role": "content"}],
            })
        self.assertEqual(resolved.relative_path, relative)

    def test_fails_closed_when_no_candidate_matches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = WebDavArtifactSource(FakeWebDav({}), Path(directory))  # type: ignore[arg-type]
            with self.assertRaises(ArtifactResolutionError):
                source.resolve_primary({"id": 7, "fileName": "Synthetic.epub", "unitFiles": []})

    def test_resolves_one_bounded_nested_title_folder(self) -> None:
        name = "Synthetic Title - Synthetic Author.epub"
        parent = WebDavResource("/dock/Synthetic Author/", None, None, None, True)
        child = WebDavResource("/dock/Synthetic Author/Synthetic Title (123)/", None, None, None, True)
        nested = "Synthetic Author/Synthetic Title (123)/" + name
        file_resource = WebDavResource("/dock/" + nested, "etag", 100, None, False)
        resources = {"Synthetic Author": parent, "child": child, nested: file_resource}
        with tempfile.TemporaryDirectory() as directory:
            source = WebDavArtifactSource(FakeWebDav(resources), Path(directory))  # type: ignore[arg-type]
            resolved = source.resolve_primary({
                "id": 8, "fileName": name, "fileSize": 100, "format": "epub",
                "unitFiles": [{"fileName": name, "fileSize": 100, "format": "epub", "role": "content"}],
            })
        self.assertEqual(resolved.relative_path, nested)


if __name__ == "__main__":
    unittest.main()

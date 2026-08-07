from types import SimpleNamespace

import pytest

from src.core.language_router import LanguageDetectionError, LanguageRouter


def test_language_router_prefers_nearest_build_file_for_nested_java_project(tmp_path):
    (tmp_path / "package.json").write_text('{"name":"root-web"}', encoding="utf-8")
    backend = tmp_path / "backend"
    backend.mkdir()
    (backend / "build.gradle").write_text(
        "plugins { id 'java' }\n",
        encoding="utf-8",
    )

    plan = SimpleNamespace(
        snapshot_path=str(tmp_path),
        target_file=str(
            backend
            / "src"
            / "test"
            / "java"
            / "cucumber"
            / "stepDefinitions"
            / "UserStepDefinition.java"
        ),
    )

    assert LanguageRouter().detect_language(plan) == "java"


def test_language_router_cache_is_scoped_to_target_build_context(tmp_path):
    (tmp_path / "package.json").write_text('{"name":"root-web"}', encoding="utf-8")
    backend = tmp_path / "backend"
    backend.mkdir()
    (backend / "build.gradle").write_text(
        "plugins { id 'java' }\n",
        encoding="utf-8",
    )

    router = LanguageRouter()
    backend_plan = SimpleNamespace(
        snapshot_path=str(tmp_path),
        target_file=str(backend / "src" / "test" / "java" / "BackendSteps.java"),
    )
    root_plan = SimpleNamespace(
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "src" / "test" / "java" / "RootSteps.java"),
    )

    assert router.detect_language(backend_plan) == "java"
    with pytest.raises(LanguageDetectionError, match="Inconsistência"):
        router.detect_language(root_plan)

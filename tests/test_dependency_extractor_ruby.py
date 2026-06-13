from textwrap import dedent

from src.core.dependency_extractor import DependencyExtractor


def test_dependency_extractor_parses_ruby_gems_from_gemfile_lock(tmp_path):
    (tmp_path / "Gemfile.lock").write_text(
        dedent(
            """
            GEM
              remote: https://rubygems.org/
              specs:
                aruba (0.14.14)
                cucumber (3.2.0)
                rspec (3.13.2)
                rubocop (1.84.1)

            PLATFORMS
              ruby
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    deps = DependencyExtractor().extract(tmp_path, "ruby")
    dep_names = {dep.name for dep in deps}

    assert "rspec" in dep_names
    assert "cucumber" in dep_names
    assert "aruba" in dep_names


def test_dependency_extractor_falls_back_to_gemfile_when_lock_is_missing(tmp_path):
    (tmp_path / "Gemfile").write_text(
        dedent(
            """
            source 'https://rubygems.org'

            gem 'cucumber'
            gem 'rspec'
            gem 'capybara', '~> 3.0'
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    deps = DependencyExtractor().extract(tmp_path, "ruby")
    dep_names = {dep.name for dep in deps}

    assert "rspec" in dep_names
    assert "cucumber" in dep_names
    assert "capybara" in dep_names

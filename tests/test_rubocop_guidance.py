from src.core.rubocop_guidance import rubocop_cop_guidance


def test_maps_suppressed_exception_to_concrete_guidance():
    log = "foo.rb:13:3: W: Lint/SuppressedException: Do not suppress exceptions."
    out = rubocop_cop_guidance(log)
    assert any("Lint/SuppressedException" in l and "rescue" in l.lower() for l in out)
    assert any("StandardError" in l and "fallback" in l for l in out)


def test_line_length_is_excluded_handled_elsewhere():
    log = "foo.rb:8:81: C: Layout/LineLength: Line is too long. [92/80]"
    assert not any("LineLength" in l for l in rubocop_cop_guidance(log))


def test_multiple_cops_deduped_and_covered():
    log = (
        "a.rb:1:3: W: Lint/SuppressedException: x\n"
        "b.rb:2:1: C: Metrics/MethodLength: y\n"
        "c.rb:3:3: W: Lint/SuppressedException: z"
    )
    out = rubocop_cop_guidance(log)
    assert sum("Lint/SuppressedException" in l for l in out) == 1  # dedup
    assert any("Metrics/MethodLength" in l for l in out)


def test_maps_useless_assignment_to_concrete_guidance():
    log = "foo.rb:44:3: W: Lint/UselessAssignment: Useless assignment to variable - edit."
    out = rubocop_cop_guidance(log)
    assert any("Lint/UselessAssignment" in line and "remova" in line for line in out)


def test_unknown_cop_is_ignored_not_invented():
    log = "a.rb:1:1: C: Style/SomeVeryRareCopNameXYZ: whatever"
    assert rubocop_cop_guidance(log) == []


def test_empty_or_none_log():
    assert rubocop_cop_guidance("") == []
    assert rubocop_cop_guidance(None) == []

"""
ProjectAnalyzer — Deep project analysis like GitHub Copilot.

Performs comprehensive project analysis:
1. Project structure and organization
2. Dependencies and their versions
3. Existing code patterns and conventions
4. Framework configuration
5. Environment setup
6. Related step definitions (excluding ground truth)

This provides rich context for LLMs to generate code that matches
the project's existing patterns and conventions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Set

from src.core.dependency_extractor import DependencyExtractor, Dependency
from src.utils.logger import log


@dataclass
class ProjectStructure:
    """Project structure information."""
    root_path: Path
    source_dirs: List[Path] = field(default_factory=list)
    test_dirs: List[Path] = field(default_factory=list)
    config_files: List[Path] = field(default_factory=list)
    feature_dirs: List[Path] = field(default_factory=list)
    step_definition_dirs: List[Path] = field(default_factory=list)


@dataclass
class CodePatterns:
    """Extracted code patterns from existing files."""
    http_patterns: List[str] = field(default_factory=list)
    assertion_patterns: List[str] = field(default_factory=list)
    variable_naming: str = "camelCase"  # or snake_case, PascalCase
    uses_async: bool = False
    uses_classes: bool = False
    common_imports: List[str] = field(default_factory=list)


@dataclass
class FrameworkInfo:
    """Testing framework information."""
    test_framework: str  # junit4, junit5, testng, rspec, mocha, jest
    cucumber_version: Optional[str] = None
    http_library: Optional[str] = None
    assertion_library: Optional[str] = None
    module_system: Optional[str] = None  # esm, commonjs (for Node.js)


@dataclass
class ProjectAnalysis:
    """Complete project analysis result."""
    language: str
    structure: ProjectStructure
    dependencies: List[Dependency]
    framework: FrameworkInfo
    patterns: CodePatterns
    environment_vars: Dict[str, str] = field(default_factory=dict)
    helpers: List[str] = field(default_factory=list)
    utilities: Dict[str, str] = field(default_factory=dict)


@dataclass
class ProjectKnowledge:
    """
    LEGACY COMPATIBILITY: Old API for PlanningAgent.
    Maps to new ProjectAnalysis structure.
    """
    repository: str
    language: str
    support_files: List[str] = field(default_factory=list)
    common_imports: List[str] = field(default_factory=list)
    available_utilities: Dict[str, str] = field(default_factory=dict)
    http_client: Optional[str] = None
    assertion_library: Optional[str] = None
    setup_patterns: List[str] = field(default_factory=list)
    library_usage_examples: Dict[str, str] = field(default_factory=dict)
    
    def to_context_string(self, max_chars: int = 2000) -> str:
        """Format as context string for prompts."""
        lines = [f"Project knowledge: {self.repository}", ""]
        
        if self.common_imports:
            lines.append("Common imports:")
            for imp in self.common_imports[:10]:
                lines.append(f"  {imp}")
            lines.append("")
        
        if self.http_client:
            lines.append(f"HTTP client: {self.http_client}")
        if self.assertion_library:
            lines.append(f"Assertion library: {self.assertion_library}")
        
        if self.available_utilities:
            lines.append("")
            lines.append("Available utilities:")
            for name, signature in list(self.available_utilities.items())[:5]:
                lines.append(f"  - {name}: {signature}")

        if self.support_files:
            lines.append("")
            lines.append("Support Files:")
            for file_path in self.support_files[:5]:
                lines.append(f"  - {file_path}")
        
        if self.setup_patterns:
            lines.append("")
            lines.append("Setup/teardown patterns:")
            for pattern in self.setup_patterns[:3]:
                lines.append(f"  - {pattern}")
        
        if self.library_usage_examples:
            lines.append("")
            lines.append("Usage examples:")
            for lib, example in list(self.library_usage_examples.items())[:5]:
                lines.append(f"  - {lib}: {example}")
        
        result = "\n".join(lines)
        
        # Truncate if needed
        if len(result) > max_chars:
            result = result[:max_chars] + "\n... (truncated)"
        
        return result


class ProjectAnalyzer:
    """
    Analyzes projects deeply to provide rich context for code generation.
    
    Similar to how GitHub Copilot or Cursor AI analyze your codebase
    before suggesting code.
    """
    
    def __init__(self):
        self.dep_extractor = DependencyExtractor()
    
    def analyze(
        self,
        repo_path: Path,
        language: str,
        target_file: Path,
    ) -> ProjectAnalysis:
        """
        Perform deep project analysis.
        
        Args:
            repo_path: Project root path
            language: Detected language
            target_file: File being generated (excluded from analysis)
            
        Returns:
            Complete project analysis
        """
        log.info(f"  🔍 Deep project analysis starting...")
        
        # 1. Analyze structure
        structure = self._analyze_structure(repo_path, language)
        log.info(f"    ✓ Structure analyzed: {len(structure.step_definition_dirs)} step dirs found")
        
        # 2. Extract dependencies
        dependencies = self.dep_extractor.extract(repo_path, language)
        log.info(f"    ✓ Dependencies extracted: {len(dependencies)} packages")
        
        # 3. Detect framework
        framework = self._detect_framework(dependencies, repo_path, language)
        log.info(f"    ✓ Framework detected: {framework.test_framework}")
        
        # 4. Extract code patterns (excluding target file)
        patterns = self._extract_patterns(
            structure.step_definition_dirs,
            language,
            target_file
        )
        log.info(f"    ✓ Patterns extracted: {len(patterns.http_patterns)} HTTP patterns")
        
        # 5. Extract environment configuration
        env_vars = self._extract_environment(repo_path, language)
        log.info(f"    ✓ Environment variables: {len(env_vars)} found")
        
        # 6. Find helpers
        helpers = self._find_helpers(repo_path, language)
        log.info(f"    ✓ Helpers found: {len(helpers)}")

        # 7. Extract helper/utilities signatures
        utilities = self._extract_available_utilities(repo_path, language)
        log.info(f"    ✓ Utilities extracted: {len(utilities)}")

        analysis = ProjectAnalysis(
            language=language,
            structure=structure,
            dependencies=dependencies,
            framework=framework,
            patterns=patterns,
            environment_vars=env_vars,
            helpers=helpers,
            utilities=utilities,
        )
        
        log.info(f"  ✅ Deep project analysis complete")
        return analysis
    
    def _analyze_structure(self, repo_path: Path, language: str) -> ProjectStructure:
        """Analyze project directory structure."""
        structure = ProjectStructure(root_path=repo_path)
        
        if language == "java":
            # Maven/Gradle structure
            structure.source_dirs = [
                d for d in [
                    repo_path / "src" / "main" / "java",
                    repo_path / "src" / "main",
                ]
                if d.exists()
            ]
            structure.test_dirs = [
                d for d in [
                    repo_path / "src" / "test" / "java",
                    repo_path / "src" / "test",
                ]
                if d.exists()
            ]
            structure.config_files = [
                f for f in [
                    repo_path / "pom.xml",
                    repo_path / "build.gradle",
                    repo_path / "build.gradle.kts",
                ]
                if f.exists()
            ]
            
        elif language == "ruby":
            structure.source_dirs = [
                d for d in [repo_path / "lib", repo_path / "app"]
                if d.exists()
            ]
            structure.test_dirs = [
                d for d in [repo_path / "spec", repo_path / "test"]
                if d.exists()
            ]
            structure.config_files = [
                f for f in [
                    repo_path / "Gemfile",
                    repo_path / "Gemfile.lock",
                    repo_path / "config.ru",
                ]
                if f.exists()
            ]
            
        else:  # Node.js
            structure.source_dirs = [
                d for d in [repo_path / "src", repo_path / "lib"]
                if d.exists()
            ]
            structure.test_dirs = [
                d for d in [repo_path / "test", repo_path / "tests", repo_path / "spec"]
                if d.exists()
            ]
            structure.config_files = [
                f for f in [
                    repo_path / "package.json",
                    repo_path / "tsconfig.json",
                    repo_path / "cucumber.js",
                ]
                if f.exists()
            ]
        
        # Find feature directories
        for pattern in ["**/features", "**/feature"]:
            structure.feature_dirs.extend(repo_path.glob(pattern))
        
        # Find step definition directories
        for feature_dir in structure.feature_dirs:
            step_dirs = list(feature_dir.glob("**/step_definitions")) + \
                       list(feature_dir.glob("**/steps"))
            structure.step_definition_dirs.extend(step_dirs)
        
        return structure
    
    def _detect_framework(
        self,
        dependencies: List[Dependency],
        repo_path: Path,
        language: str
    ) -> FrameworkInfo:
        """Detect testing framework and related tools."""
        dep_names = " ".join(d.name.lower() for d in dependencies)
        
        if language == "java":
            # Test framework
            if "junit-jupiter" in dep_names or "junit:junit:5" in dep_names:
                test_fw = "junit5"
            elif "testng" in dep_names:
                test_fw = "testng"
            else:
                test_fw = "junit4"
            
            # HTTP library
            if "rest-assured" in dep_names:
                http_lib = "rest-assured"
            elif "okhttp" in dep_names:
                http_lib = "okhttp"
            elif "httpclient" in dep_names:
                http_lib = "httpclient"
            else:
                http_lib = None
            
            # Assertion library (usually same as test framework)
            assertion_lib = test_fw
            
            return FrameworkInfo(
                test_framework=test_fw,
                http_library=http_lib,
                assertion_library=assertion_lib,
            )
            
        elif language == "ruby":
            # Test framework
            if "rspec" in dep_names:
                test_fw = "rspec"
            elif "minitest" in dep_names:
                test_fw = "minitest"
            else:
                test_fw = "test-unit"
            
            # HTTP library
            if "httparty" in dep_names:
                http_lib = "httparty"
            elif "rest-client" in dep_names or "rest_client" in dep_names:
                http_lib = "rest-client"
            elif "faraday" in dep_names:
                http_lib = "faraday"
            else:
                http_lib = "net/http"
            
            return FrameworkInfo(
                test_framework=test_fw,
                http_library=http_lib,
                assertion_library=test_fw,
            )
            
        else:  # Node.js
            # Test framework
            if "jest" in dep_names:
                test_fw = "jest"
            elif "mocha" in dep_names:
                test_fw = "mocha"
            else:
                test_fw = "cucumber-js"
            
            # HTTP library
            if "axios" in dep_names:
                http_lib = "axios"
            elif "supertest" in dep_names:
                http_lib = "supertest"
            elif "node-fetch" in dep_names:
                http_lib = "node-fetch"
            else:
                http_lib = "fetch"
            
            # Assertion library
            if "chai" in dep_names:
                assertion_lib = "chai"
            elif "jest" in dep_names:
                assertion_lib = "jest"
            else:
                assertion_lib = "assert"
            
            # Module system
            package_json = repo_path / "package.json"
            module_system = "commonjs"
            if package_json.exists():
                try:
                    with open(package_json) as f:
                        data = json.load(f)
                        if data.get("type") == "module":
                            module_system = "esm"
                except Exception:
                    pass
            
            return FrameworkInfo(
                test_framework=test_fw,
                http_library=http_lib,
                assertion_library=assertion_lib,
                module_system=module_system,
            )
    
    def _extract_patterns(
        self,
        step_dirs: List[Path],
        language: str,
        target_file: Path,
    ) -> CodePatterns:
        """Extract code patterns from existing step definitions."""
        patterns = CodePatterns()
        
        target_resolved = target_file.resolve()
        analyzed_files = 0
        
        for step_dir in step_dirs:
            if not step_dir.exists():
                continue
            
            # Find step definition files
            if language == "java":
                patterns_to_scan = ["**/*.java"]
            elif language == "ruby":
                patterns_to_scan = ["**/*.rb"]
            else:
                # pathlib.Path.glob não suporta brace expansion como **/*.{ts,js}
                patterns_to_scan = ["**/*.ts", "**/*.js"]

            for pattern in patterns_to_scan:
                for file_path in step_dir.glob(pattern):
                    # CRITICAL: Skip target file (ground truth)
                    if file_path.resolve() == target_resolved:
                        log.warning(f"    🚫 EXCLUDED from analysis: {file_path.name} (ground truth)")
                        continue

                    try:
                        content = file_path.read_text()
                        self._analyze_code_content(content, language, patterns)
                        analyzed_files += 1
                        log.info(f"    ✓ Analyzed: {file_path.name}")

                        if analyzed_files >= 5:  # Limit analysis
                            break
                    except Exception:
                        continue

                if analyzed_files >= 5:
                    break
            
            if analyzed_files >= 5:
                break
        
        log.info(f"    ✓ Analyzed {analyzed_files} existing step files")
        return patterns
    
    def _analyze_code_content(self, content: str, language: str, patterns: CodePatterns):
        """Analyze code content to extract patterns."""
        
        if language == "java":
            # HTTP patterns
            if "given()" in content.lower() or "RestAssured" in content:
                patterns.http_patterns.append("REST Assured: given().get(url)")
            if "OkHttpClient" in content:
                patterns.http_patterns.append("OkHttp: new OkHttpClient()")
            
            # Assertions
            if "assertEquals" in content:
                patterns.assertion_patterns.append("JUnit: assertEquals(expected, actual)")
            if "assertThat" in content:
                patterns.assertion_patterns.append("Hamcrest: assertThat(actual, is(expected))")
            
            # Naming convention
            patterns.variable_naming = "camelCase"
            patterns.uses_classes = True
            
            # Common imports
            for line in content.splitlines()[:20]:
                if line.strip().startswith("import "):
                    patterns.common_imports.append(line.strip())
        
        elif language == "ruby":
            # HTTP patterns
            if "HTTParty.get" in content:
                patterns.http_patterns.append("HTTParty: HTTParty.get(url)")
            if "RestClient.get" in content:
                patterns.http_patterns.append("RestClient: RestClient.get(url)")
            
            # Assertions
            if "expect(" in content and ".to eq" in content:
                patterns.assertion_patterns.append("RSpec: expect(actual).to eq(expected)")
            if "assert_equal" in content:
                patterns.assertion_patterns.append("Minitest: assert_equal expected, actual")
            
            # Naming convention
            patterns.variable_naming = "snake_case"
            patterns.uses_classes = "class " in content
            
            # Common requires
            for line in content.splitlines()[:20]:
                if line.strip().startswith("require "):
                    patterns.common_imports.append(line.strip())
        
        else:  # Node.js
            # HTTP patterns
            if "axios.get" in content or "axios.post" in content:
                patterns.http_patterns.append("axios: await axios.get(url)")
            if "request(" in content and "supertest" in content:
                patterns.http_patterns.append("supertest: await request(app).get('/path')")
            
            # Assertions
            if "expect(" in content and ".to.equal" in content:
                patterns.assertion_patterns.append("Chai: expect(actual).to.equal(expected)")
            if "assert.strictEqual" in content:
                patterns.assertion_patterns.append("assert: assert.strictEqual(actual, expected)")
            
            # Async/await
            patterns.uses_async = "async " in content or "await " in content
            
            # Naming convention
            patterns.variable_naming = "camelCase"
            
            # Common imports
            for line in content.splitlines()[:20]:
                if "import " in line or "require(" in line:
                    patterns.common_imports.append(line.strip())
    
    def _extract_environment(self, repo_path: Path, language: str) -> Dict[str, str]:
        """Extract environment variables and configuration."""
        env_vars = {}
        
        # .env file
        env_file = repo_path / ".env"
        if env_file.exists():
            try:
                content = env_file.read_text()
                for line in content.splitlines():
                    if "=" in line and not line.strip().startswith("#"):
                        key, value = line.split("=", 1)
                        env_vars[key.strip()] = value.strip()
            except Exception:
                pass
        
        # Language-specific config
        if language == "ruby":
            # config/cucumber.yml
            cucumber_yml = repo_path / "config" / "cucumber.yml"
            if cucumber_yml.exists():
                env_vars["cucumber_config"] = "config/cucumber.yml exists"
        
        elif language in ("typescript", "javascript"):
            # cucumber.js
            cucumber_js = repo_path / "cucumber.js"
            if cucumber_js.exists():
                env_vars["cucumber_config"] = "cucumber.js exists"
        
        return env_vars

    @staticmethod
    def _should_skip_path(path: Path) -> bool:
        skipped_parts = {
            "node_modules",
            ".git",
            ".tmp",
            "coverage",
            "dist",
            "build",
            "vendor",
            "__pycache__",
        }
        return any(part in skipped_parts for part in path.parts)

    def _helper_globs(self, language: str) -> List[str]:
        if language == "ruby":
            return [
                "**/features/support/*.rb",
                "**/*helper*.rb",
                "**/*factory*.rb",
                "**/*fixture*.rb",
                "**/*world*.rb",
            ]
        if language == "java":
            return [
                "**/*Helper.java",
                "**/*Factory.java",
                "**/*Arranger.java",
                "**/*Fixture*.java",
                "**/*World*.java",
            ]
        return [
            "**/features/support/*.ts",
            "**/features/support/*.js",
            "**/*Factory.ts",
            "**/*Factory.js",
            "**/*Arranger.ts",
            "**/*Arranger.js",
            "**/*Helper*.ts",
            "**/*Helper*.js",
            "**/*Fixture*.ts",
            "**/*Fixture*.js",
            "**/*World.ts",
            "**/*World.js",
            "**/*Hooks.ts",
            "**/*Hooks.js",
            "**/*Mother*.ts",
            "**/*Mother*.js",
        ]

    def _helper_label(self, path: Path) -> str:
        name = path.name.lower()
        if "world" in name:
            return "custom world"
        if "hook" in name:
            return "hooks"
        if "factory" in name:
            return "fixture factory"
        if "arranger" in name:
            return "environment arranger"
        if "fixture" in name:
            return "fixture helper"
        if "mother" in name:
            return "test mother"
        if "helper" in name:
            return "helper"
        return "support file"

    def _collect_helper_files(self, repo_path: Path, language: str, limit: int = 12) -> List[Path]:
        files: List[Path] = []
        seen: Set[Path] = set()
        for pattern in self._helper_globs(language):
            for file_path in repo_path.glob(pattern):
                if not file_path.is_file() or self._should_skip_path(file_path):
                    continue
                resolved = file_path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                files.append(file_path)
                if len(files) >= limit:
                    return files
        return files
    
    def _find_helpers(self, repo_path: Path, language: str) -> List[str]:
        """Find helper files and utilities."""
        helpers: List[str] = []
        for helper_file in self._collect_helper_files(repo_path, language):
            try:
                relative = helper_file.relative_to(repo_path)
            except ValueError:
                relative = helper_file
            helpers.append(f"{relative} ({self._helper_label(helper_file)})")
        return helpers

    def _extract_available_utilities(self, repo_path: Path, language: str) -> Dict[str, str]:
        utilities: Dict[str, str] = {}
        for helper_file in self._collect_helper_files(repo_path, language):
            try:
                content = helper_file.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            try:
                relative = helper_file.relative_to(repo_path)
            except ValueError:
                relative = helper_file

            for name, signature in self._extract_utility_signatures(content, language, helper_file.name):
                if name in utilities:
                    continue
                utilities[name] = f"{signature} [{relative}]"
                if len(utilities) >= 12:
                    return utilities
        return utilities

    def _extract_utility_signatures(
        self,
        content: str,
        language: str,
        file_name: str,
    ) -> List[tuple[str, str]]:
        if language in ("typescript", "javascript", "nodejs"):
            return self._extract_node_utility_signatures(content, file_name)
        if language == "ruby":
            return self._extract_ruby_utility_signatures(content, file_name)
        if language == "java":
            return self._extract_java_utility_signatures(content, file_name)
        return []

    @staticmethod
    def _extract_node_utility_signatures(content: str, file_name: str) -> List[tuple[str, str]]:
        signatures: List[tuple[str, str]] = []
        seen = set()
        class_names = re.findall(r"(?:export\s+)?class\s+([A-Z][A-Za-z0-9_]*)", content)
        for class_name in class_names[:3]:
            key = class_name
            if key not in seen:
                seen.add(key)
                signatures.append((key, f"class {class_name}"))
            method_re = re.compile(
                rf"(?:public\s+|private\s+|protected\s+)?(?:static\s+)?(?:async\s+)?([A-Za-z_]\w*)\s*(?:<[^>]+>)?\(([^)]*)\)",
                re.MULTILINE,
            )
            for method_name, params in method_re.findall(content):
                if method_name in {"if", "for", "while", "switch", "catch"}:
                    continue
                key = f"{class_name}.{method_name}"
                if key in seen:
                    continue
                seen.add(key)
                signatures.append((key, f"{method_name}({params.strip()})"))
                if len(signatures) >= 8:
                    return signatures

        function_re = re.compile(
            r"(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*(?:<[^>]+>)?\(([^)]*)\)",
            re.MULTILINE,
        )
        for function_name, params in function_re.findall(content):
            if function_name in seen:
                continue
            seen.add(function_name)
            signatures.append((function_name, f"{function_name}({params.strip()})"))
            if len(signatures) >= 8:
                return signatures

        if not signatures:
            signatures.append((Path(file_name).stem, f"module {file_name}"))
        return signatures

    @staticmethod
    def _extract_ruby_utility_signatures(content: str, file_name: str) -> List[tuple[str, str]]:
        signatures: List[tuple[str, str]] = []
        seen = set()
        for class_name in re.findall(r"^\s*class\s+([A-Z][A-Za-z0-9_:]*)", content, flags=re.MULTILINE):
            if class_name not in seen:
                seen.add(class_name)
                signatures.append((class_name, f"class {class_name}"))
        for method_name, params in re.findall(
            r"^\s*def\s+(?:self\.)?([A-Za-z_]\w*[!?=]?)\s*(?:\(([^)]*)\))?",
            content,
            flags=re.MULTILINE,
        ):
            key = method_name
            if key in seen:
                continue
            seen.add(key)
            signatures.append((key, f"{method_name}({(params or '').strip()})"))
            if len(signatures) >= 8:
                return signatures
        if not signatures:
            signatures.append((Path(file_name).stem, f"module {file_name}"))
        return signatures

    @staticmethod
    def _extract_java_utility_signatures(content: str, file_name: str) -> List[tuple[str, str]]:
        signatures: List[tuple[str, str]] = []
        seen = set()
        class_match = re.search(r"\bclass\s+([A-Z][A-Za-z0-9_]*)", content)
        class_name = class_match.group(1) if class_match else Path(file_name).stem
        if class_name not in seen:
            seen.add(class_name)
            signatures.append((class_name, f"class {class_name}"))

        method_re = re.compile(
            r"^\s*(?:public|protected|private)\s+(?:static\s+)?[A-Za-z0-9_<>\[\], ?]+\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)",
            flags=re.MULTILINE,
        )
        for method_name, params in method_re.findall(content):
            key = f"{class_name}.{method_name}"
            if key in seen:
                continue
            seen.add(key)
            signatures.append((key, f"{method_name}({params.strip()})"))
            if len(signatures) >= 8:
                return signatures
        return signatures
    
    def format_for_prompt(self, analysis: ProjectAnalysis) -> str:
        """
        Format analysis as rich context for LLM prompt.
        
        Returns structured, detailed context similar to what
        GitHub Copilot or Cursor AI would use.
        """
        lines = ["=== PROJECT CONTEXT ===", ""]
        
        # Language and framework
        lines.append(f"Language: {analysis.language}")
        lines.append(f"Test Framework: {analysis.framework.test_framework}")
        if analysis.framework.http_library:
            lines.append(f"HTTP Library: {analysis.framework.http_library}")
        if analysis.framework.assertion_library:
            lines.append(f"Assertion Library: {analysis.framework.assertion_library}")
        lines.append("")
        
        # Dependencies
        if analysis.dependencies:
            lines.append("Available Dependencies:")
            for dep in analysis.dependencies[:15]:
                lines.append(f"  - {dep.name}" + (f" ({dep.description})" if dep.description else ""))
            if len(analysis.dependencies) > 15:
                lines.append(f"  ... and {len(analysis.dependencies) - 15} more")
            lines.append("")
        
        # Code patterns from existing files
        if analysis.patterns.http_patterns:
            lines.append("HTTP Patterns Used in This Project:")
            for pattern in set(analysis.patterns.http_patterns):  # Remove duplicates
                lines.append(f"  ✓ {pattern}")
            lines.append("")
        
        if analysis.patterns.assertion_patterns:
            lines.append("Assertion Patterns Used in This Project:")
            for pattern in set(analysis.patterns.assertion_patterns):
                lines.append(f"  ✓ {pattern}")
            lines.append("")
        
        # Naming conventions
        lines.append(f"Naming Convention: {analysis.patterns.variable_naming}")
        if analysis.patterns.uses_async:
            lines.append("Uses async/await pattern")
        lines.append("")
        
        # Helpers
        if analysis.helpers:
            lines.append("Available Helpers:")
            for helper in analysis.helpers:
                lines.append(f"  - {helper}")
            lines.append("")

        if analysis.utilities:
            lines.append("Available Utilities:")
            for name, signature in list(analysis.utilities.items())[:8]:
                lines.append(f"  - {name}: {signature}")
            lines.append("")
        
        # Environment
        if analysis.environment_vars:
            lines.append("Environment Configuration:")
            for key, value in list(analysis.environment_vars.items())[:5]:
                lines.append(f"  {key}={value}")
            lines.append("")
        
        lines.append("=== END PROJECT CONTEXT ===")
        return "\n".join(lines)


# ============================================================================
# LEGACY COMPATIBILITY LAYER
# ============================================================================

def analyze_project(
    snapshot_path: str,
    repository: str,
    language: str,
    *,
    target_file: Optional[str] = None,
) -> ProjectKnowledge:
    """
    LEGACY FUNCTION: Compatibility wrapper for old API.
    
    Converts new ProjectAnalysis to old ProjectKnowledge format.
    """
    repo_path = Path(snapshot_path)
    
    resolved_target_file = Path(target_file) if target_file else repo_path / "dummy_target.tmp"
    
    analyzer = ProjectAnalyzer()
    
    try:
        analysis = analyzer.analyze(repo_path, language, resolved_target_file)
        
        # Convert to old format
        knowledge = ProjectKnowledge(
            repository=repository,
            language=language,
        )
        
        # Map common imports
        if analysis.patterns.common_imports:
            knowledge.common_imports = analysis.patterns.common_imports[:15]
        
        # Map HTTP client
        knowledge.http_client = analysis.framework.http_library
        knowledge.assertion_library = analysis.framework.assertion_library
        
        # Map support files (helpers)
        knowledge.support_files = analysis.helpers
        knowledge.available_utilities = dict(analysis.utilities)
        
        # Map library usage examples from patterns
        if analysis.patterns.http_patterns:
            for pattern in analysis.patterns.http_patterns:
                # Extract lib name
                if "REST Assured" in pattern:
                    knowledge.library_usage_examples["rest-assured"] = pattern
                elif "supertest" in pattern:
                    knowledge.library_usage_examples["supertest"] = pattern
                elif "axios" in pattern:
                    knowledge.library_usage_examples["axios"] = pattern
                elif "HTTParty" in pattern:
                    knowledge.library_usage_examples["httparty"] = pattern
        
        # Map setup patterns
        if analysis.helpers:
            knowledge.setup_patterns.extend(analysis.helpers[:3])
        
        return knowledge
        
    except Exception as e:
        log.warning(f"  ⚠️  ProjectAnalyzer failed: {e}")
        # Return minimal knowledge
        return ProjectKnowledge(repository=repository, language=language)

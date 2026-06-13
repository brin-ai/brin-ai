"""
DependencyExtractor — Extrai dependências disponíveis em projetos.

Extrai e estrutura dependências de:
- Java: pom.xml (Maven) ou build.gradle (Gradle)
- Ruby: Gemfile.lock
- Node.js: package.json

Isso permite que agentes saibam exatamente quais bibliotecas usar.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict

from src.utils.logger import log


@dataclass
class Dependency:
    """Representa uma dependência do projeto."""
    name: str
    version: Optional[str] = None
    scope: Optional[str] = None  # compile, test, runtime, etc
    description: Optional[str] = None
    
    def __str__(self) -> str:
        """Representação string para uso em prompts."""
        parts = [self.name]
        if self.version:
            parts.append(f"@{self.version}")
        if self.description:
            parts.append(f"({self.description})")
        return "".join(parts) if not self.description else f"{parts[0]}@{self.version or '*'} ({self.description})"


class DependencyExtractor:
    """Extrai dependências disponíveis de arquivos de build."""
    
    # Descrições comuns de bibliotecas
    KNOWN_LIBS = {
        # Java
        "cucumber-java": "Cucumber JVM for Java",
        "cucumber-junit": "Cucumber JUnit integration",
        "cucumber-testng": "Cucumber TestNG integration",
        "junit": "JUnit testing framework",
        "junit-jupiter": "JUnit 5",
        "testng": "TestNG framework",
        "rest-assured": "REST API testing",
        "okhttp3": "HTTP client",
        "httpclient": "Apache HTTP client",
        "gson": "JSON serialization",
        "jackson": "JSON serialization",
        
        # Ruby
        "cucumber": "Cucumber BDD framework",
        "rspec": "RSpec testing framework",
        "capybara": "Web application testing",
        "httparty": "HTTP client",
        "rest-client": "REST client",
        "webmock": "HTTP stubbing",
        "database_cleaner": "Database cleaning",
        
        # Node.js
        "@cucumber/cucumber": "Cucumber.js",
        "axios": "HTTP client",
        "supertest": "HTTP assertions",
        "chai": "Assertion library",
        "expect": "Assertion library",
        "mocha": "Test framework",
        "jest": "Test framework",
        "puppeteer": "Headless browser",
        "playwright": "Browser automation",
    }
    
    def extract(self, repo_path: Path, language: str) -> List[Dependency]:
        """
        Extrai dependências do projeto.
        
        Args:
            repo_path: Caminho do repositório
            language: Linguagem detectada (java, ruby, typescript, javascript)
            
        Returns:
            Lista de dependências encontradas
        """
        if language == "java":
            return self._extract_java(repo_path)
        elif language == "ruby":
            return self._extract_ruby(repo_path)
        elif language == "nodejs" or language in ("typescript", "javascript"):
            return self._extract_nodejs(repo_path)
        else:
            log.warning(f"  ⚠️  Linguagem não suportada para extração: {language}")
            return []
    
    def _extract_java(self, repo_path: Path) -> List[Dependency]:
        """Extrai dependências Java de pom.xml ou build.gradle."""
        deps = []
        
        # Tentar Maven primeiro
        pom_xml = repo_path / "pom.xml"
        if pom_xml.exists():
            deps.extend(self._parse_pom_xml(pom_xml))
        
        # Tentar Gradle
        build_gradle = repo_path / "build.gradle"
        if build_gradle.exists():
            deps.extend(self._parse_gradle(build_gradle))
        
        log.info(f"  📦 Java dependencies encontradas: {len(deps)}")
        return deps
    
    def _parse_pom_xml(self, pom_path: Path) -> List[Dependency]:
        """Parse pom.xml para extrair dependências."""
        deps = []
        try:
            tree = ET.parse(pom_path)
            root = tree.getroot()
            
            # Namespace Maven
            ns = {"m": "http://maven.apache.org/POM/4.0.0"}
            
            # Extrair dependências
            for dep_elem in root.findall(".//m:dependency", ns):
                group_id = dep_elem.find("m:groupId", ns)
                artifact_id = dep_elem.find("m:artifactId", ns)
                version = dep_elem.find("m:version", ns)
                scope = dep_elem.find("m:scope", ns)
                
                if artifact_id is not None:
                    name = artifact_id.text
                    full_name = f"{group_id.text}:{name}" if group_id is not None else name
                    
                    deps.append(Dependency(
                        name=full_name,
                        version=version.text if version is not None else None,
                        scope=scope.text if scope is not None else "compile",
                        description=self._get_description(name)
                    ))
        except Exception as e:
            log.warning(f"  ⚠️  Erro ao parsear pom.xml: {e}")
        
        return deps
    
    def _parse_gradle(self, gradle_path: Path) -> List[Dependency]:
        """Parse build.gradle para extrair dependências (simples, baseado em regex)."""
        deps = []
        try:
            content = gradle_path.read_text()
            
            # Regex simples para dependências Gradle
            # Exemplo: implementation 'io.cucumber:cucumber-java:7.0.0'
            pattern = r"(?:implementation|testImplementation|api|compile|testCompile)\s+['\"]([^:'\"]+):([^:'\"]+)(?::([^'\"]+))?['\"]"
            
            for match in re.finditer(pattern, content):
                group_id, artifact_id, version = match.groups()
                name = artifact_id
                full_name = f"{group_id}:{artifact_id}"
                
                deps.append(Dependency(
                    name=full_name,
                    version=version,
                    description=self._get_description(name)
                ))
        except Exception as e:
            log.warning(f"  ⚠️  Erro ao parsear build.gradle: {e}")
        
        return deps
    
    def _extract_ruby(self, repo_path: Path) -> List[Dependency]:
        """Extrai gems Ruby de Gemfile.lock, com fallback para Gemfile."""
        deps: List[Dependency] = []
        seen_names: Dict[str, Dependency] = {}

        gemfile_lock = repo_path / "Gemfile.lock"
        if gemfile_lock.exists():
            try:
                content = gemfile_lock.read_text(encoding="utf-8", errors="replace")

                # Parse Gemfile.lock preservando indentação.
                # Gems top-level aparecem com 4 espaços e dependências transitivas com mais indentação.
                in_specs = False
                for raw_line in content.splitlines():
                    stripped = raw_line.strip()

                    if stripped == "specs:":
                        in_specs = True
                        continue

                    if in_specs and raw_line and not raw_line.startswith("    "):
                        in_specs = False

                    if not in_specs or not stripped:
                        continue

                    match = re.match(r"^\s{4,}([A-Za-z0-9_.-]+)\s+\(([^)]+)\)", raw_line)
                    if not match:
                        continue

                    name, version = match.groups()
                    seen_names.setdefault(
                        name,
                        Dependency(
                            name=name,
                            version=version,
                            description=self._get_description(name),
                        ),
                    )
            except Exception as e:
                log.warning(f"  ⚠️  Erro ao parsear Gemfile.lock: {e}")
        else:
            log.warning("  ⚠️  Gemfile.lock não encontrado")

        if not seen_names:
            gemfile = repo_path / "Gemfile"
            if gemfile.exists():
                try:
                    content = gemfile.read_text(encoding="utf-8", errors="replace")
                    for match in re.finditer(
                        r"^\s*gem\s+['\"]([^'\"]+)['\"](?:\s*,\s*['\"]([^'\"]+)['\"])?",
                        content,
                        flags=re.MULTILINE,
                    ):
                        name, version = match.groups()
                        seen_names.setdefault(
                            name,
                            Dependency(
                                name=name,
                                version=version,
                                description=self._get_description(name),
                            ),
                        )
                except Exception as e:
                    log.warning(f"  ⚠️  Erro ao parsear Gemfile: {e}")

        deps = list(seen_names.values())
        log.info(f"  📦 Ruby gems encontradas: {len(deps)}")
        return deps
    
    def _extract_nodejs(self, repo_path: Path) -> List[Dependency]:
        """Extrai dependências Node.js de package.json."""
        deps = []
        
        package_json = repo_path / "package.json"
        if not package_json.exists():
            log.warning("  ⚠️  package.json não encontrado")
            return deps
        
        try:
            with open(package_json) as f:
                data = json.load(f)
            
            # Combinar dependencies e devDependencies
            all_deps = {
                **data.get("dependencies", {}),
                **data.get("devDependencies", {}),
            }
            
            for name, version in all_deps.items():
                deps.append(Dependency(
                    name=name,
                    version=version,
                    description=self._get_description(name)
                ))
        except Exception as e:
            log.warning(f"  ⚠️  Erro ao parsear package.json: {e}")
        
        log.info(f"  📦 Node.js packages encontrados: {len(deps)}")
        return deps
    
    def _get_description(self, name: str) -> Optional[str]:
        """Retorna descrição conhecida de uma lib, se disponível."""
        # Buscar nome completo ou parte final
        if name in self.KNOWN_LIBS:
            return self.KNOWN_LIBS[name]
        
        # Tentar nome sem prefixo (ex: @cucumber/cucumber -> cucumber)
        simple_name = name.split("/")[-1].split(":")[-1]
        return self.KNOWN_LIBS.get(simple_name)
    
    def format_for_prompt(self, deps: List[Dependency], max_items: int = 30) -> str:
        """
        Formata dependências para inclusão em prompt LLM.
        
        Args:
            deps: Lista de dependências
            max_items: Número máximo de itens a incluir
            
        Returns:
            String formatada para o prompt
        """
        if not deps:
            return "⚠️  No dependencies found - use only standard library"
        
        # Ordenar por relevância (libs de teste primeiro)
        test_keywords = ["cucumber", "junit", "testng", "rspec", "mocha", "jest", "chai"]
        
        def relevance(dep: Dependency) -> int:
            name_lower = dep.name.lower()
            if any(kw in name_lower for kw in test_keywords):
                return 0  # Alta prioridade
            return 1
        
        sorted_deps = sorted(deps, key=relevance)[:max_items]
        
        lines = ["AVAILABLE DEPENDENCIES:"]
        for dep in sorted_deps:
            lines.append(f"  - {dep}")
        
        # Adicionar aviso sobre libs não disponíveis
        lines.append("")
        lines.append("⚠️  DO NOT use libraries not listed above!")
        lines.append("    They will cause 'Cannot find module' or import errors.")
        
        return "\n".join(lines)

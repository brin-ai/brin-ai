"""
TrajectorySaver — Salva trajetória completa de geração de código.

Responsabilidades:
- Salvar cada step definition gerado em cada tentativa
- Organizar por modelo, repositório, cenário
- Permitir análise posterior das tentativas
- Manter histórico completo para debugging

Estrutura de pastas:
output/
  trajectories/
    {model_name}/
      {repository}/
        {scenario_id}/
          attempt_1_generation.{ext}
          attempt_2_correction.{ext}
          attempt_3_correction.{ext}
          metadata.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.logger import log


class TrajectorySaver:
    """
    Salva trajetória completa de cada execução para análise posterior.
    """
    
    def __init__(self, base_path: str = "output/trajectories"):
        """
        Args:
            base_path: Diretório base para salvar trajetórias
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def get_trajectory_dir(
        self,
        model_name: str,
        repository: str,
        scenario_name: str,
    ) -> Path:
        """Retorna o diretório canônico da trajetória para este cenário."""
        model_safe = self._sanitize_name(model_name)
        repo_safe = self._sanitize_name(repository)
        scenario_safe = self._sanitize_name(scenario_name)
        return self.base_path / model_safe / repo_safe / scenario_safe

    def build_replay_manifest(
        self,
        *,
        model_name: str,
        repository: str,
        scenario_name: str,
        attempt: Optional[int] = None,
        phase: Optional[str] = None,
        file_extension: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Constrói um manifesto determinístico de paths para replay."""
        trajectory_dir = self.get_trajectory_dir(model_name, repository, scenario_name)
        manifest: Dict[str, Any] = {
            "trajectory_dir": str(trajectory_dir),
            "metadata_path": str(trajectory_dir / "metadata.json"),
            "tool_trace_path": str(trajectory_dir / "tool_trace.json"),
        }

        if attempt is not None:
            manifest["error_log_path"] = str(trajectory_dir / f"attempt_{attempt:02d}_error.log")
            if phase:
                manifest["attempt_metadata_path"] = str(
                    trajectory_dir / f"attempt_{attempt:02d}_{phase}_meta.json"
                )
                if file_extension:
                    manifest["code_path"] = str(
                        trajectory_dir / f"attempt_{attempt:02d}_{phase}{file_extension}"
                    )

        return manifest
    
    def save_attempt(
        self,
        model_name: str,
        repository: str,
        scenario_name: str,
        language: str,
        attempt: int,
        phase: str,  # "generation", "correction", "regeneration"
        code: str,
        file_extension: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Salva código gerado em uma tentativa específica.
        
        Args:
            model_name: Nome do modelo usado
            repository: Nome do repositório
            scenario_name: Nome do cenário
            language: Linguagem (nodejs, ruby, java)
            attempt: Número da tentativa (1-based)
            phase: Fase da tentativa
            code: Código gerado
            file_extension: Extensão do arquivo (.ts, .rb, .java)
            metadata: Metadados adicionais opcionais
            
        Returns:
            Path para o arquivo salvo
        """
        trajectory_dir = self.get_trajectory_dir(model_name, repository, scenario_name)
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        
        # Nome do arquivo
        filename = f"attempt_{attempt:02d}_{phase}{file_extension}"
        file_path = trajectory_dir / filename
        
        # Salva código
        file_path.write_text(code, encoding="utf-8")
        
        # Salva metadados se fornecidos
        if metadata:
            self._save_attempt_metadata(
                trajectory_dir,
                attempt,
                phase,
                metadata
            )
        
        log.debug(f"  💾 Trajetória salva: {file_path}")
        
        return file_path
    
    def save_final_result(
        self,
        model_name: str,
        repository: str,
        scenario_name: str,
        result: Dict[str, Any],
    ) -> Path:
        """
        Salva resultado final da execução completa.
        
        Args:
            model_name: Nome do modelo
            repository: Nome do repositório
            scenario_name: Nome do cenário
            result: Resultado completo do pipeline
            
        Returns:
            Path para metadata.json
        """
        trajectory_dir = self.get_trajectory_dir(model_name, repository, scenario_name)
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        
        metadata_path = trajectory_dir / "metadata.json"
        
        # Enriquece resultado com info de trajeto
        enriched = {
            **result,
            "trajectory": {
                "model": model_name,
                "repository": repository,
                "scenario": scenario_name,
                "saved_at": datetime.now().isoformat(),
                "trajectory_dir": str(trajectory_dir),
            }
        }
        
        metadata_path.write_text(
            json.dumps(enriched, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        
        log.info(f"  📊 Metadata salva: {metadata_path}")
        
        return metadata_path

    def save_tool_trace(
        self,
        model_name: str,
        repository: str,
        scenario_name: str,
        tool_trace: Dict[str, Any],
    ) -> Path:
        """Salva uma visão compacta e ordenada das tool calls da trajetória."""
        trajectory_dir = self.get_trajectory_dir(model_name, repository, scenario_name)
        trajectory_dir.mkdir(parents=True, exist_ok=True)

        tool_trace_path = trajectory_dir / "tool_trace.json"
        payload = {
            "model": model_name,
            "repository": repository,
            "scenario": scenario_name,
            "saved_at": datetime.now().isoformat(),
            "tool_trace": tool_trace,
        }
        tool_trace_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        log.info(f"  🧰 Tool trace salvo: {tool_trace_path}")
        return tool_trace_path
    
    def save_error_log(
        self,
        model_name: str,
        repository: str,
        scenario_name: str,
        attempt: int,
        error_log: str,
    ) -> Path:
        """
        Salva log de erro de uma tentativa específica.
        
        Args:
            model_name: Nome do modelo
            repository: Nome do repositório
            scenario_name: Nome do cenário
            attempt: Número da tentativa
            error_log: Log de erro
            
        Returns:
            Path para o arquivo de log
        """
        trajectory_dir = self.get_trajectory_dir(model_name, repository, scenario_name)
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        
        log_path = trajectory_dir / f"attempt_{attempt:02d}_error.log"
        log_path.write_text(error_log, encoding="utf-8")
        
        return log_path
    
    def _save_attempt_metadata(
        self,
        trajectory_dir: Path,
        attempt: int,
        phase: str,
        metadata: Dict[str, Any],
    ) -> None:
        """Salva metadados de uma tentativa específica."""
        meta_path = trajectory_dir / f"attempt_{attempt:02d}_{phase}_meta.json"
        
        enriched = {
            **metadata,
            "attempt": attempt,
            "phase": phase,
            "saved_at": datetime.now().isoformat(),
        }
        
        meta_path.write_text(
            json.dumps(enriched, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
    
    def _sanitize_name(self, name: str) -> str:
        """
        Sanitiza nome para uso em filesystem.
        
        Remove caracteres especiais e limita tamanho.
        """
        # Remove caracteres problemáticos
        safe = name.replace("/", "_")
        safe = safe.replace("\\", "_")
        safe = safe.replace(":", "_")
        safe = safe.replace(" ", "_")
        safe = safe.replace('"', "")
        safe = safe.replace("'", "")
        
        # Remove sequências de underscores
        while "__" in safe:
            safe = safe.replace("__", "_")
        
        # Limita tamanho
        if len(safe) > 100:
            safe = safe[:100]
        
        return safe.strip("_")
    
    def get_trajectory_summary(
        self,
        model_name: Optional[str] = None,
        repository: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retorna resumo das trajetórias salvas.
        
        Args:
            model_name: Filtrar por modelo (opcional)
            repository: Filtrar por repositório (opcional)
            
        Returns:
            Dict com estatísticas das trajetórias
        """
        total_trajectories = 0
        trajectories_by_model = {}
        trajectories_by_repo = {}
        
        # Percorre estrutura de diretórios
        for model_dir in self.base_path.iterdir():
            if not model_dir.is_dir():
                continue
            
            if model_name and model_dir.name != self._sanitize_name(model_name):
                continue
            
            model_count = 0
            
            for repo_dir in model_dir.iterdir():
                if not repo_dir.is_dir():
                    continue
                
                if repository and repo_dir.name != self._sanitize_name(repository):
                    continue
                
                repo_count = 0
                
                for scenario_dir in repo_dir.iterdir():
                    if not scenario_dir.is_dir():
                        continue
                    
                    # Conta tentativas neste cenário
                    attempts = len(list(scenario_dir.glob("attempt_*.ts"))) + \
                              len(list(scenario_dir.glob("attempt_*.rb"))) + \
                              len(list(scenario_dir.glob("attempt_*.java"))) + \
                              len(list(scenario_dir.glob("attempt_*.js")))
                    
                    if attempts > 0:
                        total_trajectories += 1
                        model_count += 1
                        repo_count += 1
                
                if repo_count > 0:
                    trajectories_by_repo[repo_dir.name] = repo_count
            
            if model_count > 0:
                trajectories_by_model[model_dir.name] = model_count
        
        return {
            "total_trajectories": total_trajectories,
            "by_model": trajectories_by_model,
            "by_repository": trajectories_by_repo,
            "base_path": str(self.base_path),
        }
    
    def list_attempts(
        self,
        model_name: str,
        repository: str,
        scenario_name: str,
    ) -> List[Dict[str, Any]]:
        """
        Lista todas as tentativas de um cenário específico.
        
        Returns:
            Lista de dicts com info de cada tentativa
        """
        trajectory_dir = self.get_trajectory_dir(model_name, repository, scenario_name)
        
        if not trajectory_dir.exists():
            return []
        
        attempts = []
        
        # Busca arquivos de tentativas
        for file_path in sorted(trajectory_dir.glob("attempt_*")):
            if file_path.suffix in [".ts", ".rb", ".java", ".js"]:
                # Extrai info do nome do arquivo
                parts = file_path.stem.split("_")
                if len(parts) >= 3:
                    attempt_num = int(parts[1])
                    phase = "_".join(parts[2:])
                    
                    # Verifica se tem metadata
                    meta_path = trajectory_dir / f"{file_path.stem}_meta.json"
                    metadata = None
                    if meta_path.exists():
                        try:
                            metadata = json.loads(meta_path.read_text())
                        except Exception:
                            pass
                    
                    # Verifica se tem log de erro
                    error_log_path = trajectory_dir / f"attempt_{attempt_num:02d}_error.log"
                    has_error = error_log_path.exists()
                    
                    attempts.append({
                        "attempt": attempt_num,
                        "phase": phase,
                        "file": str(file_path),
                        "size_bytes": file_path.stat().st_size,
                        "has_metadata": metadata is not None,
                        "has_error_log": has_error,
                        "metadata": metadata,
                    })
        
        return attempts

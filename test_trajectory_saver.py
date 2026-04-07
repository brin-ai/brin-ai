#!/usr/bin/env python3
"""
Script de teste para o TrajectorySaver.

Testa:
1. Salvamento de tentativas
2. Salvamento de error logs
3. Salvamento de metadata final
4. Listagem de tentativas
5. Sumário de trajetórias
"""

import json
from pathlib import Path
from src.core.trajectory_saver import TrajectorySaver


def test_trajectory_saver():
    """Testa todas as funcionalidades do TrajectorySaver."""
    
    print("=" * 70)
    print("🧪 TESTE: TrajectorySaver")
    print("=" * 70)
    
    # Inicializa com diretório de teste
    saver = TrajectorySaver(base_path="output/test_trajectories")
    
    # Dados de teste
    model_name = "qwen2.5-coder:7b"
    repository = "test/repo"
    scenario = "user_login"
    language = "nodejs"
    
    # ─── TESTE 1: Salvar tentativa de geração ─────────────────────────────
    print("\n📝 Teste 1: Salvando tentativa de geração...")
    
    code_gen = '''
import { Given, When, Then } from '@cucumber/cucumber';

Given('I am on the login page', async function() {
    await this.page.goto('/login');
});
'''
    
    file_path = saver.save_attempt(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario,
        language=language,
        attempt=1,
        phase="generation",
        code=code_gen,
        file_extension=".ts",
        metadata={
            "target_file": "/path/to/steps.ts",
            "agent": "UnifiedStepsAgent",
        }
    )
    
    print(f"   ✅ Salvo em: {file_path}")
    assert file_path.exists(), "Arquivo não foi salvo!"
    
    # ─── TESTE 2: Salvar tentativa de correção ────────────────────────────
    print("\n📝 Teste 2: Salvando tentativa de correção...")
    
    code_corr = '''
import { Given, When, Then } from '@cucumber/cucumber';
import { expect } from 'chai';

Given('I am on the login page', async function() {
    await this.page.goto('/login');
    expect(this.page.url()).to.include('/login');
});
'''
    
    file_path = saver.save_attempt(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario,
        language=language,
        attempt=2,
        phase="correction",
        code=code_corr,
        file_extension=".ts",
        metadata={
            "target_file": "/path/to/steps.ts",
            "agent": "CorrectionAgent",
        }
    )
    
    print(f"   ✅ Salvo em: {file_path}")
    assert file_path.exists(), "Arquivo não foi salvo!"
    
    # ─── TESTE 3: Salvar error log ─────────────────────────────────────────
    print("\n📝 Teste 3: Salvando error log...")
    
    error_log = """
Error: Cannot find module 'chai'
    at Function.Module._resolveFilename (internal/modules/cjs/loader.js:636:15)
    at Function.Module._load (internal/modules/cjs/loader.js:562:25)
"""
    
    log_path = saver.save_error_log(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario,
        attempt=1,
        error_log=error_log,
    )
    
    print(f"   ✅ Error log salvo em: {log_path}")
    assert log_path.exists(), "Error log não foi salvo!"
    
    # ─── TESTE 4: Salvar metadata final ────────────────────────────────────
    print("\n📝 Teste 4: Salvando metadata final...")
    
    result = {
        "repository": repository,
        "language": language,
        "scenario_name": scenario,
        "success": True,
        "attempts": 2,
        "final_code": code_corr,
        "cucumber_metrics": {
            "scenarios": {"passed": 1, "failed": 0},
            "steps": {"passed": 3, "failed": 0},
        },
    }
    
    meta_path = saver.save_final_result(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario,
        result=result,
    )
    
    print(f"   ✅ Metadata salva em: {meta_path}")
    assert meta_path.exists(), "Metadata não foi salva!"
    
    # Verifica conteúdo
    metadata = json.loads(meta_path.read_text())
    assert "trajectory" in metadata, "Campo 'trajectory' ausente!"
    print(f"   ✅ Metadata válida com {len(metadata)} campos")
    
    # ─── TESTE 5: Listar tentativas ────────────────────────────────────────
    print("\n📝 Teste 5: Listando tentativas...")
    
    attempts = saver.list_attempts(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario,
    )
    
    print(f"   ✅ Encontradas {len(attempts)} tentativas:")
    for att in attempts:
        print(f"      • Tentativa {att['attempt']:02d} ({att['phase']}): {att['size_bytes']} bytes")
    
    assert len(attempts) == 2, f"Esperado 2 tentativas, encontradas {len(attempts)}"
    
    # ─── TESTE 6: Sumário de trajetórias ───────────────────────────────────
    print("\n📝 Teste 6: Sumário de trajetórias...")
    
    summary = saver.get_trajectory_summary()
    
    print(f"   ✅ Total de trajetórias: {summary['total_trajectories']}")
    print(f"   ✅ Por modelo:")
    for model, count in summary['by_model'].items():
        print(f"      • {model}: {count}")
    print(f"   ✅ Por repositório:")
    for repo, count in summary['by_repository'].items():
        print(f"      • {repo}: {count}")
    
    assert summary['total_trajectories'] >= 1, "Nenhuma trajetória encontrada!"
    
    # ─── TESTE 7: Sanitização de nomes ─────────────────────────────────────
    print("\n📝 Teste 7: Testando sanitização de nomes...")
    
    unsafe_names = [
        "repo/with/slashes",
        "repo:with:colons",
        'repo"with"quotes',
        "repo with spaces",
        "repo__with__many__underscores",
    ]
    
    for unsafe in unsafe_names:
        safe = saver._sanitize_name(unsafe)
        print(f"      '{unsafe}' → '{safe}'")
        assert "/" not in safe, f"'/' não removido: {safe}"
        assert ":" not in safe, f"':' não removido: {safe}"
        assert '"' not in safe, f"'\"' não removido: {safe}"
        assert "__" not in safe, f"'__' não removido: {safe}"
    
    print("   ✅ Sanitização funcionando corretamente!")
    
    # ─── RESUMO ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("✅ TODOS OS TESTES PASSARAM!")
    print("=" * 70)
    
    # Mostra estrutura de diretórios criada
    print("\n📁 Estrutura de diretórios criada:")
    base_path = Path("output/test_trajectories")
    for path in sorted(base_path.rglob("*")):
        if path.is_file():
            rel_path = path.relative_to(base_path)
            size = path.stat().st_size
            print(f"   {rel_path} ({size} bytes)")


if __name__ == "__main__":
    test_trajectory_saver()

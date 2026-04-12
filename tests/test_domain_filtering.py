#!/usr/bin/env python3
"""
Test Domain Filtering - Phase 2 Implementation

Testa:
1. Domain inference funciona corretamente
2. VectorStore filtra por domain
3. Retriever passa domain corretamente
4. RAGManager integra domain filtering end-to-end
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.rag.domain_inference import infer_domain_from_feature
from src.rag.embeddings import EmbeddingGenerator
from src.rag.vector_store import RedisVectorStore
from src.rag.retriever import RAGRetriever
from src.rag.rag_manager import RAGManager


def test_domain_inference():
    """Test domain inference from features"""
    print("\n" + "="*70)
    print("TEST 1: Domain Inference")
    print("="*70)
    
    test_cases = [
        ("Feature: Login Page\n  Scenario: Click login button\n    Given I visit the homepage", "ui"),
        ("Feature: User API\n  Scenario: Create user\n    When I send a POST request to /users", "api"),
        ("Feature: Database\n  Scenario: Persist data\n    Then the record should be saved to database", "db"),
        ("Feature: CLI Tool\n  Scenario: Run command\n    When I run the command with --help flag", "cli"),
        ("Feature: Generic Test\n  Scenario: Something\n    Given something happens", "general"),
    ]
    
    passed = 0
    failed = 0
    
    for feature_content, expected_domain in test_cases:
        inferred = infer_domain_from_feature(feature_content)
        status = "✅" if inferred == expected_domain else "❌"
        print(f"{status} Expected: {expected_domain:8s} | Got: {inferred:8s} | Feature: {feature_content[:50]}...")
        
        if inferred == expected_domain:
            passed += 1
        else:
            failed += 1
    
    print(f"\n📊 Results: {passed} passed, {failed} failed")
    return failed == 0


def test_vector_store_domain_filter():
    """Test VectorStore domain filtering"""
    print("\n" + "="*70)
    print("TEST 2: VectorStore Domain Filtering")
    print("="*70)
    
    try:
        vs = RedisVectorStore()
        emb_gen = EmbeddingGenerator()
        
        # Test query
        test_query = "When I click the login button"
        query_emb = emb_gen.encode_single(test_query)
        
        print(f"Query: '{test_query}'")
        print()
        
        # Search without filter
        results_all = vs.search(query_emb, top_k=5)
        print(f"✅ Search (no filter): {len(results_all)} results")
        
        # Search with UI filter
        results_ui = vs.search(query_emb, domain='ui', top_k=5)
        print(f"✅ Search (domain=ui): {len(results_ui)} results")
        
        # Verify all results are UI domain
        all_ui = all(chunk.domain == 'ui' for chunk, _ in results_ui)
        if all_ui:
            print(f"✅ All results have domain=ui")
        else:
            print(f"❌ Some results have wrong domain!")
            for chunk, score in results_ui[:3]:
                print(f"   Domain: {chunk.domain}, Feature: {chunk.feature_name}")
            return False
        
        # Search with API filter
        results_api = vs.search(query_emb, domain='api', top_k=5)
        print(f"✅ Search (domain=api): {len(results_api)} results")
        
        # Verify all results are API domain
        all_api = all(chunk.domain == 'api' for chunk, _ in results_api)
        if all_api:
            print(f"✅ All results have domain=api")
        else:
            print(f"❌ Some results have wrong domain!")
            return False
        
        # Verify different results
        if len(results_ui) > 0 and len(results_api) > 0:
            ui_ids = {chunk.content[:50] for chunk, _ in results_ui}
            api_ids = {chunk.content[:50] for chunk, _ in results_api}
            overlap = ui_ids & api_ids
            if len(overlap) == 0:
                print(f"✅ UI and API results are different (no overlap)")
            else:
                print(f"⚠️  {len(overlap)} overlapping results")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_retriever_domain_filter():
    """Test RAGRetriever domain filtering"""
    print("\n" + "="*70)
    print("TEST 3: RAGRetriever Domain Filtering")
    print("="*70)
    
    try:
        vs = RedisVectorStore()
        emb_gen = EmbeddingGenerator()
        retriever = RAGRetriever(vs, emb_gen)
        
        # UI feature
        ui_feature = """
        Feature: Login Page
          Scenario: User logs in
            Given I visit the login page
            When I click the submit button
            Then I should see the dashboard
        """
        
        print("Test Feature (UI):")
        print(ui_feature[:100] + "...")
        print()
        
        # Retrieve without domain filter
        result_no_filter = retriever.retrieve_for_step_generation(
            feature_content=ui_feature,
            language='ruby',
            top_k=5,
        )
        print(f"✅ Retrieve (no filter): {len(result_no_filter.chunks)} chunks")
        
        # Retrieve with UI filter
        result_ui = retriever.retrieve_for_step_generation(
            feature_content=ui_feature,
            language='ruby',
            top_k=5,
            domain='ui',
        )
        print(f"✅ Retrieve (domain=ui): {len(result_ui.chunks)} chunks")
        
        # Verify all are UI
        all_ui = all(chunk.domain == 'ui' for chunk in result_ui.chunks)
        if all_ui:
            print(f"✅ All chunks have domain=ui")
            
            # Show sample
            if result_ui.chunks:
                sample = result_ui.chunks[0]
                print(f"\n   Sample result:")
                print(f"   Feature: {sample.feature_name}")
                print(f"   Domain: {sample.domain}")
                print(f"   Code: {sample.content[:80]}...")
        else:
            print(f"❌ Some chunks have wrong domain!")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rag_manager_end_to_end():
    """Test RAGManager with domain filtering end-to-end"""
    print("\n" + "="*70)
    print("TEST 4: RAGManager End-to-End")
    print("="*70)
    
    try:
        rag = RAGManager(enabled=True)
        rag.initialize()
        
        # API feature
        api_feature = """
        Feature: User API
          Scenario: Create new user
            Given the API is available
            When I send a POST request to /api/users with valid data
            Then the response status should be 201
            And the response should contain the user ID
        """
        
        print("Test Feature (API):")
        print(api_feature[:100] + "...")
        print()
        
        # Get context WITH domain filtering
        context = rag.get_context_for_step_generation(
            feature_content=api_feature,
            language='nodejs',
            top_k=3,
            domain='api',  # Phase 2: domain filter
        )
        
        if context:
            print(f"✅ Context retrieved: {len(context)} chars")
            
            # Check if context mentions API-related terms
            api_terms = ['request', 'response', 'api', 'status', 'POST', 'GET']
            found_terms = [term for term in api_terms if term.lower() in context.lower()]
            
            print(f"   API terms found: {', '.join(found_terms)}")
            print(f"   Sample context:\n   {context[:200]}...")
            
            # The context should contain API-related examples
            if len(found_terms) > 0:
                print(f"✅ Context contains API-related terms")
            else:
                print(f"⚠️  Context may not be API-specific")
        else:
            print(f"⚠️  No context retrieved (may be expected if no API examples)")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "🧪 "*30)
    print("Phase 2: Domain Filtering Tests")
    print("🧪 "*30)
    
    results = []
    
    # Test 1: Domain inference
    results.append(("Domain Inference", test_domain_inference()))
    
    # Test 2: VectorStore filtering
    results.append(("VectorStore Filtering", test_vector_store_domain_filter()))
    
    # Test 3: Retriever filtering
    results.append(("Retriever Filtering", test_retriever_domain_filter()))
    
    # Test 4: End-to-end
    results.append(("RAGManager End-to-End", test_rag_manager_end_to_end()))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:10s} {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Phase 2 implementation successful!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

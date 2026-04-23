#!/usr/bin/env python3
"""
Test Agent Responses - Verify RAG output quality
"""

import os
from dotenv import load_dotenv
load_dotenv()

from agent import build_agent
from langchain_core.messages import HumanMessage

# Test queries covering main intents
TEST_QUERIES = [
    "What documents do I need to apply to Easwari Engineering College?",
    "How do I apply to VIT Vellore? What are the admission steps?",
    "What entrance exams are required for Anna University Chennai?",
    "What are the courses offered at SRM University Chennai?",
    "What is the eligibility criteria for NIT Trichy B.Tech?",
    "How much fee do I have to pay for B.Tech at IIT Madras?",
]

def test_agent():
    print("=" * 80)
    print("AGENT VERIFICATION TEST")
    print("=" * 80)
    
    try:
        # Initialize agent
        print("\n[INIT] Building agent...")
        graph, retriever = build_agent()
        print("[INIT] Agent ready!\n")
        
        # Run test queries
        for i, query in enumerate(TEST_QUERIES, 1):
            print(f"\n{'='*80}")
            print(f"TEST {i}/{len(TEST_QUERIES)}")
            print(f"{'='*80}")
            print(f"QUERY: {query}\n")
            
            try:
                # Initialize state
                initial_state = {
                    "messages": [HumanMessage(content=query)],
                    "intent": None,
                    "college_filter": None,
                    "retrieved_chunks": [],
                    "retry_count": 0,
                    "needs_clarification": False,
                    "clarification_question": None,
                    "college_match_confidence": 0.0,
                    "synthesized_flow": "",
                    "final_answer": "",
                }
                
                # Run graph
                result = graph.invoke(initial_state)
                
                # Display results
                print(f"\n{'─' * 80}")
                print(f"INTENT DETECTED: {result.get('intent', 'N/A')}")
                print(f"COLLEGE: {result.get('college_filter') or 'Any/Multiple'}")
                print(f"NEEDS CLARIFICATION: {result.get('needs_clarification', False)}")
                print(f"{'─' * 80}\n")
                
                answer = result.get("final_answer", "No answer generated")
                print(f"ANSWER:\n{answer}\n")
                
                # Quality indicator
                answer_len = len(answer)
                has_structure = any(x in answer for x in ['1.', '•', '-', '✓', 'Step'])
                quality = "✓ GOOD" if answer_len > 100 and has_structure else "✗ POOR"
                print(f"[QUALITY] Length={answer_len} chars, Structured={has_structure} → {quality}\n")
                
            except Exception as e:
                print(f"[ERROR] Test failed: {e}\n")
                import traceback
                traceback.print_exc()
        
        print(f"\n{'=' * 80}")
        print("TEST SUITE COMPLETE")
        print(f"{'=' * 80}\n")
        
    except Exception as e:
        print(f"[FATAL] Failed to initialize agent: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_agent()

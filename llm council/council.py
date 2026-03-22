"""
LLM Council - Multi-Model Deliberation System
3-Stage Process: Individual Responses → Peer Review → Chairman Synthesis
"""

import yaml
import time
import re
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from providers import UnifiedProvider


class CouncilMember:
    """Represents a council member"""
    def __init__(self, name: str, provider: str, model: str, role: str, 
                 temperature: float = 0.7, enabled: bool = True):
        self.name = name
        self.provider = provider
        self.model = model
        self.role = role
        self.temperature = temperature
        self.enabled = enabled


class LLMCouncil:
    """Main council orchestrator - Karpathy-style 3-stage deliberation"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize provider
        self.provider = UnifiedProvider(self.config)
        
        # Load council members
        self.all_members = self._load_members()
        self.chairman = self._load_chairman()
        
        # Get active preset
        self.active_preset = self.config.get('active_preset', 'high_quality')
        self.active_members = self._get_active_members()
        
        print(f"[Council] Initialized with preset: {self.active_preset}")
        print(f"[Council] Active members: {len(self.active_members)}")
    
    def _load_members(self) -> List[CouncilMember]:
        """Load all council members from config"""
        members = []
        for m in self.config['council']['members']:
            members.append(CouncilMember(
                name=m['name'],
                provider=m['provider'],
                model=m['model'],
                role=m['role'],
                temperature=m.get('temperature', 0.7),
                enabled=m.get('enabled', True)
            ))
        return members
    
    def _load_chairman(self) -> CouncilMember:
        """Load chairman from config"""
        c = self.config['council']['chairman']
        return CouncilMember(
            name=c['name'],
            provider=c['provider'],
            model=c['model'],
            role='Chairman - Final synthesis',
            temperature=c.get('temperature', 0.6)
        )
    
    def _get_active_members(self) -> List[CouncilMember]:
        """Get active members based on current preset"""
        preset = self.config['presets'][self.active_preset]
        active_names = preset['members']
        
        active = []
        for name in active_names:
            member = next((m for m in self.all_members if m.name == name), None)
            if member and member.enabled:
                active.append(member)
        
        return active
    
    def stage1_gather_responses(self, question: str) -> List[Dict[str, Any]]:
        """Stage 1: Get initial responses from all council members"""
        print("\n" + "=" * 70)
        print("STAGE 1: Gathering Individual Responses")
        print("=" * 70)
        
        responses = []
        parallel = self.config.get('behavior', {}).get('parallel_execution', True)
        max_tokens = self.config.get('behavior', {}).get('max_tokens', {}).get('member_response', 2000)
        
        if parallel:
            # Parallel execution
            max_workers = self.config.get('behavior', {}).get('max_parallel_workers', 2)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_member = {
                    executor.submit(self._get_member_response, member, question, max_tokens): member
                    for member in self.active_members
                }
                
                for future in as_completed(future_to_member):
                    member = future_to_member[future]
                    try:
                        response = future.result()
                        responses.append(response)
                        print(f"  [OK] {member.name} responded")
                    except Exception as e:
                        print(f"  [ERROR] {member.name} failed: {e}")
                        responses.append({
                            'member': member.name,
                            'provider': member.provider,
                            'model': member.model,
                            'response': f"Error: {str(e)}",
                            'role': member.role
                        })
        else:
            # Sequential execution
            for member in self.active_members:
                response = self._get_member_response(member, question, max_tokens)
                responses.append(response)
                print(f"  [OK] {member.name} responded")
        
        return responses
    
    def _get_member_response(self, member: CouncilMember, question: str, max_tokens: int) -> Dict[str, Any]:
        """Get response from a single council member"""
        prompt = f"""You are {member.name}, a council member with expertise in {member.role}.

Question: {question}

Provide your perspective on this question. Be concise but thorough (2-3 paragraphs).
Stay true to your area of expertise."""

        response = self.provider.generate(
            provider=member.provider,
            model=member.model,
            prompt=prompt,
            temperature=member.temperature,
            max_tokens=max_tokens
        )
        
        return {
            'member': member.name,
            'provider': member.provider,
            'model': member.model,
            'response': response,
            'role': member.role
        }
    
    def stage2_peer_review(self, question: str, responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Stage 2: Anonymized peer review and ranking"""
        print("\n" + "=" * 70)
        print("STAGE 2: Peer Review & Ranking (Anonymized)")
        print("=" * 70)
        
        # Create anonymized responses
        anonymized = []
        for i, resp in enumerate(responses):
            letter = chr(65 + i)  # A, B, C, D...
            anonymized.append(f"Response {letter}:\n{resp['response']}")
        
        anonymous_text = "\n\n---\n\n".join(anonymized)
        
        # Collect reviews and rankings
        reviews = []
        rankings = {}
        max_tokens = self.config.get('behavior', {}).get('max_tokens', {}).get('peer_review', 1000)
        
        for member in self.active_members:
            print(f"  {member.name} reviewing...")
            
            review_prompt = f"""You are evaluating {len(responses)} responses to: "{question}"

The responses (identities hidden):

{anonymous_text}

Task:
1. Briefly evaluate each response's strengths and weaknesses
2. Rank them from best to worst based on accuracy, completeness, and clarity
3. End with: RANKING: [Best] to [Worst]

Format your final ranking as: RANKING: Response X, Response Y, Response Z

Be objective and constructive."""

            review = self.provider.generate(
                provider=member.provider,
                model=member.model,
                prompt=review_prompt,
                temperature=0.5,
                max_tokens=max_tokens
            )
            
            reviews.append({'reviewer': member.name, 'review': review})
            
            # Extract ranking
            ranking = self._parse_ranking(review)
            if ranking:
                for rank_pos, letter in enumerate(ranking):
                    idx = ord(letter) - 65
                    if 0 <= idx < len(responses):
                        if idx not in rankings:
                            rankings[idx] = []
                        rankings[idx].append(rank_pos + 1)
        
        # Calculate aggregate rankings
        aggregate_rankings = []
        for idx, resp in enumerate(responses):
            votes = rankings.get(idx, [len(responses)])
            avg_rank = sum(votes) / len(votes) if votes else len(responses)
            
            aggregate_rankings.append({
                'member': resp['member'],
                'provider': resp['provider'],
                'model': resp['model'],
                'avg_rank': avg_rank,
                'votes': votes,
                'response': resp['response']
            })
        
        aggregate_rankings.sort(key=lambda x: x['avg_rank'])
        
        # Print rankings
        print("\n  Rankings:")
        for i, rank in enumerate(aggregate_rankings):
            print(f"    #{i+1}: {rank['member']} (avg rank: {rank['avg_rank']:.2f})")
        
        return {'reviews': reviews, 'rankings': aggregate_rankings}
    
    def _parse_ranking(self, review: str) -> List[str]:
        """Parse ranking from review text"""
        match = re.search(r'RANKING:\s*(.+?)(?:\n|$)', review, re.IGNORECASE)
        if match:
            ranking_text = match.group(1)
            letters = re.findall(r'Response ([A-Z])', ranking_text)
            return letters
        return []
    
    def stage3_chairman_synthesis(self, question: str, responses: List[Dict[str, Any]], 
                                  review_data: Dict[str, Any]) -> str:
        """Stage 3: Chairman creates final synthesis"""
        print("\n" + "=" * 70)
        print("STAGE 3: Chairman's Final Synthesis")
        print("=" * 70)
        
        rankings = review_data['rankings']
        max_tokens = self.config.get('behavior', {}).get('max_tokens', {}).get('chairman_synthesis', 3000)
        
        responses_text = []
        for i, rank in enumerate(rankings):
            responses_text.append(
                f"{rank['member']} (Rank #{i+1}, Avg: {rank['avg_rank']:.2f}):\n{rank['response']}"
            )
        
        synthesis_prompt = f"""You are the Chairman of the LLM Council. The council has deliberated on:

"{question}"

Here are all responses with their peer-review rankings (lower rank = better):

{chr(10).join(responses_text)}

Based on these responses and rankings, provide a comprehensive final answer that:
1. Synthesizes the best insights from all responses
2. Gives more weight to higher-ranked responses
3. Resolves any contradictions or disagreements
4. Provides clear, actionable guidance
5. Acknowledges different perspectives where relevant

Be thorough but concise (3-4 paragraphs)."""

        print("  Chairman deliberating...")
        final_answer = self.provider.generate(
            provider=self.chairman.provider,
            model=self.chairman.model,
            prompt=synthesis_prompt,
            temperature=self.chairman.temperature,
            max_tokens=max_tokens
        )
        
        return final_answer
    
    def run(self, question: str) -> Dict[str, Any]:
        """Run complete council deliberation"""
        start_time = time.time()
        
        print("\n" + "#" * 70)
        print(" " * 25 + "LLM COUNCIL SESSION")
        print("#" * 70)
        print(f"\nQuestion: {question}\n")
        
        # Stage 1
        responses = self.stage1_gather_responses(question)
        
        # Stage 2
        review_data = self.stage2_peer_review(question, responses)
        
        # Stage 3
        final_answer = self.stage3_chairman_synthesis(question, responses, review_data)
        
        elapsed = time.time() - start_time
        
        print("\n" + "=" * 70)
        print(f"[OK] Council deliberation complete in {elapsed:.1f}s")
        print("=" * 70)
        
        return {
            'question': question,
            'responses': responses,
            'reviews': review_data['reviews'],
            'rankings': review_data['rankings'],
            'final_answer': final_answer,
            'elapsed_time': elapsed
        }


# Main entry point
if __name__ == "__main__":
    import sys
    
    # Initialize council
    council = LLMCouncil()
    
    # Get question from command line or use default
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = "Should I learn Rust or Go for backend development?"
    
    # Run council
    result = council.run(question)
    
    # Display final answer
    print("\n" + "*" * 70)
    print(" " * 28 + "FINAL ANSWER")
    print("*" * 70)
    print(f"\n{result['final_answer']}\n")
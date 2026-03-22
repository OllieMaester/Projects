"""
LLM Council with Conversation History
ChatGPT-style multi-turn conversations with context awareness
"""

import yaml
import time
import re
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from providers import UnifiedProvider
from database import ConversationDB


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


class ConversationalCouncil:
    """Council with conversation history and context awareness"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize provider and database
        self.provider = UnifiedProvider(self.config)
        self.db = ConversationDB()
        
        # Load council members
        self.all_members = self._load_members()
        self.chairman = self._load_chairman()
        
        # Get active preset
        self.active_preset = self.config.get('active_preset', 'high_quality')
        self.active_members = self._get_active_members()
        
        # Current conversation
        self.current_conversation_id = None
        
        print(f"🏛️  Conversational Council initialized")
        print(f"📋 Preset: {self.active_preset}")
        print(f"👥 Active members: {len(self.active_members)}")
    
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
    
    def new_conversation(self, title: str) -> int:
        """Start a new conversation"""
        self.current_conversation_id = self.db.create_conversation(title, self.active_preset)
        print(f"\n💬 Started new conversation: '{title}' (ID: {self.current_conversation_id})")
        return self.current_conversation_id
    
    def load_conversation(self, conversation_id: int) -> bool:
        """Load an existing conversation"""
        conv = self.db.get_conversation_details(conversation_id)
        if conv:
            self.current_conversation_id = conversation_id
            print(f"\n📂 Loaded conversation: '{conv['title']}' ({conv['total_messages']} messages)")
            return True
        else:
            print(f"❌ Conversation {conversation_id} not found")
            return False
    
    def list_conversations(self) -> List[Dict[str, Any]]:
        """List recent conversations"""
        return self.db.list_conversations()
    
    def get_context(self, max_messages: int = 6) -> str:
        """Get recent conversation context"""
        if not self.current_conversation_id:
            return ""
        return self.db.get_conversation_context(self.current_conversation_id, max_messages)
    
    def stage1_gather_responses(self, question: str, context: str = "") -> List[Dict[str, Any]]:
        """Stage 1: Get responses with conversation context"""
        print("\n" + "=" * 70)
        print("📝 STAGE 1: Gathering Individual Responses (Context-Aware)")
        print("=" * 70)
        
        responses = []
        parallel = self.config.get('behavior', {}).get('parallel_execution', True)
        max_tokens = self.config.get('behavior', {}).get('max_tokens', {}).get('member_response', 2000)
        
        if parallel:
            max_workers = self.config.get('behavior', {}).get('max_parallel_workers', 2)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_member = {
                    executor.submit(self._get_member_response, member, question, context, max_tokens): member
                    for member in self.active_members
                }
                
                for future in as_completed(future_to_member):
                    member = future_to_member[future]
                    try:
                        response = future.result()
                        responses.append(response)
                        print(f"  ✓ {member.name} responded")
                    except Exception as e:
                        print(f"  ✗ {member.name} failed: {e}")
                        responses.append({
                            'member': member.name,
                            'provider': member.provider,
                            'model': member.model,
                            'response': f"Error: {str(e)}",
                            'role': member.role
                        })
        else:
            for member in self.active_members:
                response = self._get_member_response(member, question, context, max_tokens)
                responses.append(response)
                print(f"  ✓ {member.name} responded")
        
        return responses
    
    def _get_member_response(self, member: CouncilMember, question: str, 
                            context: str, max_tokens: int) -> Dict[str, Any]:
        """Get response from a single council member with context"""
        
        # Build prompt with context
        if context:
            prompt = f"""You are {member.name}, a council member with expertise in {member.role}.

Previous conversation context:
{context}

Current question: {question}

Provide your perspective considering the conversation history. Be concise but thorough (2-3 paragraphs).
Reference previous discussion if relevant."""
        else:
            prompt = f"""You are {member.name}, a council member with expertise in {member.role}.

Question: {question}

Provide your perspective on this question. Be concise but thorough (2-3 paragraphs)."""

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
        print("🔍 STAGE 2: Peer Review & Ranking (Anonymized)")
        print("=" * 70)
        
        # Create anonymized responses
        anonymized = []
        for i, resp in enumerate(responses):
            letter = chr(65 + i)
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

Format: RANKING: Response X, Response Y, Response Z

Be objective and constructive."""

            review = self.provider.generate(
                provider=member.provider,
                model=member.model,
                prompt=review_prompt,
                temperature=0.5,
                max_tokens=max_tokens
            )
            
            reviews.append({'reviewer': member.name, 'review': review})
            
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
        
        print("\n  📊 Rankings:")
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
                                  review_data: Dict[str, Any], context: str = "") -> str:
        """Stage 3: Chairman creates final synthesis with context"""
        print("\n" + "=" * 70)
        print("👑 STAGE 3: Chairman's Final Synthesis")
        print("=" * 70)
        
        rankings = review_data['rankings']
        max_tokens = self.config.get('behavior', {}).get('max_tokens', {}).get('chairman_synthesis', 3000)
        
        responses_text = []
        for i, rank in enumerate(rankings):
            responses_text.append(
                f"{rank['member']} (Rank #{i+1}, Avg: {rank['avg_rank']:.2f}):\n{rank['response']}"
            )
        
        # Build synthesis prompt with context
        if context:
            synthesis_prompt = f"""You are the Chairman of the LLM Council. 

Previous conversation context:
{context}

The council has now deliberated on the current question:
"{question}"

Here are all responses with peer-review rankings:

{chr(10).join(responses_text)}

Provide a comprehensive final answer that:
1. Considers the conversation history
2. Synthesizes the best insights from all responses
3. Gives more weight to higher-ranked responses
4. Resolves contradictions
5. Provides clear, actionable guidance
6. References previous discussion when relevant

Be thorough but concise (3-4 paragraphs)."""
        else:
            synthesis_prompt = f"""You are the Chairman of the LLM Council. The council has deliberated on:

"{question}"

Here are all responses with peer-review rankings:

{chr(10).join(responses_text)}

Provide a comprehensive final answer that synthesizes the best insights.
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
    
    def ask(self, question: str) -> Dict[str, Any]:
        """Ask the council a question (with conversation context)"""
        
        # Auto-create conversation if needed
        if not self.current_conversation_id:
            # Generate title from first question
            title = question[:50] + "..." if len(question) > 50 else question
            self.new_conversation(title)
        
        # Get conversation context
        context = self.get_context()
        
        # Add user message
        user_msg_id = self.db.add_message(self.current_conversation_id, 'user', question)
        
        start_time = time.time()
        
        print("\n" + "🏛️ " * 35)
        print(" " * 30 + "LLM COUNCIL SESSION")
        print("🏛️ " * 35)
        print(f"\n💬 Question: {question}")
        if context:
            print(f"📝 Using context from {len(context.split('User:'))-1} previous messages")
        print()
        
        # Stage 1
        responses = self.stage1_gather_responses(question, context)
        
        # Stage 2
        review_data = self.stage2_peer_review(question, responses)
        
        # Stage 3
        final_answer = self.stage3_chairman_synthesis(question, responses, review_data, context)
        
        elapsed = time.time() - start_time
        
        # Save assistant message
        assistant_msg_id = self.db.add_message(self.current_conversation_id, 'assistant', final_answer)
        
        # Save full session details
        self.db.save_council_session(self.current_conversation_id, assistant_msg_id, {
            'question': question,
            'responses': responses,
            'rankings': review_data['rankings'],
            'final_answer': final_answer,
            'elapsed_time': elapsed
        })
        
        print("\n" + "=" * 70)
        print(f"✅ Council deliberation complete in {elapsed:.1f}s")
        print(f"💾 Saved to conversation ID: {self.current_conversation_id}")
        print("=" * 70)
        
        return {
            'question': question,
            'responses': responses,
            'reviews': review_data['reviews'],
            'rankings': review_data['rankings'],
            'final_answer': final_answer,
            'elapsed_time': elapsed,
            'conversation_id': self.current_conversation_id
        }
    
    def show_history(self):
        """Display current conversation history"""
        if not self.current_conversation_id:
            print("❌ No active conversation")
            return
        
        history = self.db.get_conversation_history(self.current_conversation_id)
        
        print("\n" + "=" * 70)
        print(f"📜 Conversation History (ID: {self.current_conversation_id})")
        print("=" * 70)
        
        for i, msg in enumerate(history, 1):
            role_icon = "👤" if msg['role'] == 'user' else "🤖"
            print(f"\n{role_icon} {msg['role'].upper()} [{msg['timestamp']}]:")
            print(f"{msg['content'][:200]}..." if len(msg['content']) > 200 else msg['content'])
        
        print("\n" + "=" * 70)


# Interactive mode
def interactive_mode():
    """ChatGPT-style interactive conversation mode"""
    council = ConversationalCouncil()
    
    print("\n" + "=" * 70)
    print("🎯 INTERACTIVE COUNCIL MODE")
    print("=" * 70)
    print("\nCommands:")
    print("  /new <title>  - Start new conversation")
    print("  /load <id>    - Load conversation by ID")
    print("  /list         - List recent conversations")
    print("  /history      - Show current conversation")
    print("  /exit         - Exit")
    print("\nJust type your question to ask the council!")
    print("=" * 70)
    
    while True:
        try:
            user_input = input("\n💬 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.startswith('/'):
                cmd_parts = user_input.split(maxsplit=1)
                cmd = cmd_parts[0].lower()
                
                if cmd == '/exit':
                    print("\n👋 Goodbye!")
                    break
                
                elif cmd == '/new':
                    title = cmd_parts[1] if len(cmd_parts) > 1 else "New Conversation"
                    council.new_conversation(title)
                
                elif cmd == '/load':
                    if len(cmd_parts) < 2:
                        print("❌ Usage: /load <conversation_id>")
                    else:
                        try:
                            conv_id = int(cmd_parts[1])
                            council.load_conversation(conv_id)
                        except ValueError:
                            print("❌ Invalid conversation ID")
                
                elif cmd == '/list':
                    convs = council.list_conversations()
                    print("\n📋 Recent Conversations:")
                    for conv in convs:
                        print(f"  {conv['id']}: {conv['title']} ({conv['total_messages']} msgs) - {conv['updated_at']}")
                
                elif cmd == '/history':
                    council.show_history()
                
                else:
                    print(f"❌ Unknown command: {cmd}")
                
                continue
            
            # Ask the council
            result = council.ask(user_input)
            
            # Display answer
            print("\n" + "🎯 " * 35)
            print(" " * 30 + "FINAL ANSWER")
            print("🎯 " * 35)
            print(f"\n{result['final_answer']}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Type /exit to quit properly.")
        except Exception as e:
            print(f"\n❌ Error: {e}")


# Main entry point
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        # Interactive mode
        interactive_mode()
    else:
        # Single question mode
        council = ConversationalCouncil()
        
        if len(sys.argv) > 1:
            question = " ".join(sys.argv[1:])
        else:
            question = "What are the key principles of good software architecture?"
        
        result = council.ask(question)
        
        print("\n" + "🎯 " * 35)
        print(" " * 30 + "FINAL ANSWER")
        print("🎯 " * 35)
        print(f"\n{result['final_answer']}\n")
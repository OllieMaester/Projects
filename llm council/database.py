"""
Database Management for LLM Council
Stores conversation history, messages, and council sessions
"""

import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
import os


class ConversationDB:
    """Manages conversation history in SQLite"""
    
    def __init__(self, db_path: str = "council_history.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Conversations table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                preset TEXT,
                total_messages INTEGER DEFAULT 0
            )
        """)
        
        # Messages table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        
        # Council sessions table (detailed council runs)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS council_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                responses TEXT NOT NULL,
                rankings TEXT NOT NULL,
                final_answer TEXT NOT NULL,
                elapsed_time REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id),
                FOREIGN KEY (message_id) REFERENCES messages(id)
            )
        """)
        
        conn.commit()
        conn.close()
    
    def create_conversation(self, title: str, preset: str = "high_quality") -> int:
        """Create a new conversation"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "INSERT INTO conversations (title, preset) VALUES (?, ?)",
            (title, preset)
        )
        
        conversation_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return conversation_id
    
    def add_message(self, conversation_id: int, role: str, content: str) -> int:
        """Add a message to conversation (role: 'user' or 'assistant')"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
            (conversation_id, role, content)
        )
        
        message_id = cursor.lastrowid
        
        # Update conversation
        cursor.execute("""
            UPDATE conversations 
            SET updated_at = CURRENT_TIMESTAMP,
                total_messages = total_messages + 1
            WHERE id = ?
        """, (conversation_id,))
        
        conn.commit()
        conn.close()
        
        return message_id
    
    def save_council_session(self, conversation_id: int, message_id: int, 
                            session_data: Dict[str, Any]):
        """Save detailed council session data"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO council_sessions 
            (conversation_id, message_id, question, responses, rankings, final_answer, elapsed_time)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            conversation_id,
            message_id,
            session_data['question'],
            json.dumps(session_data['responses']),
            json.dumps(session_data['rankings']),
            session_data['final_answer'],
            session_data['elapsed_time']
        ))
        
        conn.commit()
        conn.close()
    
    def get_conversation_history(self, conversation_id: int) -> List[Dict[str, Any]]:
        """Get all messages from a conversation"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, role, content, timestamp
            FROM messages
            WHERE conversation_id = ?
            ORDER BY timestamp ASC
        """, (conversation_id,))
        
        messages = []
        for row in cursor.fetchall():
            messages.append({
                'id': row[0],
                'role': row[1],
                'content': row[2],
                'timestamp': row[3]
            })
        
        conn.close()
        return messages
    
    def get_conversation_context(self, conversation_id: int, 
                                 max_messages: int = 10) -> str:
        """Get recent conversation context for the council"""
        messages = self.get_conversation_history(conversation_id)
        
        # Get last N messages
        recent = messages[-max_messages:] if len(messages) > max_messages else messages
        
        # Format as context
        context_parts = []
        for msg in recent:
            role = "User" if msg['role'] == 'user' else "Assistant"
            context_parts.append(f"{role}: {msg['content']}")
        
        return "\n\n".join(context_parts)
    
    def list_conversations(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List recent conversations"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, title, created_at, updated_at, preset, total_messages
            FROM conversations
            ORDER BY updated_at DESC
            LIMIT ?
        """, (limit,))
        
        conversations = []
        for row in cursor.fetchall():
            conversations.append({
                'id': row[0],
                'title': row[1],
                'created_at': row[2],
                'updated_at': row[3],
                'preset': row[4],
                'total_messages': row[5]
            })
        
        conn.close()
        return conversations
    
    def get_conversation_details(self, conversation_id: int) -> Optional[Dict[str, Any]]:
        """Get conversation with all messages"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get conversation info
        cursor.execute("""
            SELECT id, title, created_at, updated_at, preset, total_messages
            FROM conversations
            WHERE id = ?
        """, (conversation_id,))
        
        row = cursor.fetchone()
        if not row:
            conn.close()
            return None
        
        conversation = {
            'id': row[0],
            'title': row[1],
            'created_at': row[2],
            'updated_at': row[3],
            'preset': row[4],
            'total_messages': row[5],
            'messages': self.get_conversation_history(conversation_id)
        }
        
        conn.close()
        return conversation
    
    def delete_conversation(self, conversation_id: int):
        """Delete a conversation and all its messages"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM council_sessions WHERE conversation_id = ?", (conversation_id,))
        cursor.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        cursor.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        
        conn.commit()
        conn.close()
    
    def search_conversations(self, query: str) -> List[Dict[str, Any]]:
        """Search conversations by content"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT DISTINCT c.id, c.title, c.created_at, c.updated_at, c.preset, c.total_messages
            FROM conversations c
            JOIN messages m ON c.id = m.conversation_id
            WHERE m.content LIKE ? OR c.title LIKE ?
            ORDER BY c.updated_at DESC
            LIMIT 20
        """, (f"%{query}%", f"%{query}%"))
        
        conversations = []
        for row in cursor.fetchall():
            conversations.append({
                'id': row[0],
                'title': row[1],
                'created_at': row[2],
                'updated_at': row[3],
                'preset': row[4],
                'total_messages': row[5]
            })
        
        conn.close()
        return conversations


# Test the database
if __name__ == "__main__":
    print("Testing Database System...")
    print("=" * 60)
    
    # Initialize
    db = ConversationDB()
    
    # Create conversation
    conv_id = db.create_conversation("Test: Rust vs Go", "high_quality")
    print(f"✅ Created conversation ID: {conv_id}")
    
    # Add messages
    msg1 = db.add_message(conv_id, "user", "Should I learn Rust or Go?")
    print(f"✅ Added user message ID: {msg1}")
    
    msg2 = db.add_message(conv_id, "assistant", "Based on the council deliberation... [answer]")
    print(f"✅ Added assistant message ID: {msg2}")
    
    # Get history
    history = db.get_conversation_history(conv_id)
    print(f"\n📜 Conversation History ({len(history)} messages):")
    for msg in history:
        print(f"  {msg['role']}: {msg['content'][:50]}...")
    
    # List conversations
    convs = db.list_conversations()
    print(f"\n💬 Recent Conversations ({len(convs)}):")
    for conv in convs:
        print(f"  {conv['id']}: {conv['title']} ({conv['total_messages']} messages)")
    
    print("\n" + "=" * 60)
    print("✅ Database system working!")
"""Tests for preprocessing module"""
import pytest
import pandas as pd
import json
from pathlib import Path
from app.ml.preprocessing import parse_conversation, load_jsonl


def test_parse_conversation():
    """Test conversation parsing"""
    # Sample conversation data
    conv_data = {
        'post': {
            'id': 'test123',
            'title': 'Test Post',
            'subreddit': 'test',
            'score': 10
        },
        'thread': [
            {
                'id': 'turn1',
                'author': 'user1',
                'text': 'This is a test comment',
                'score': 5,
                'wiki_links': []
            },
            {
                'id': 'turn2',
                'author': 'user2',
                'text': 'This is another comment with wiki links',
                'score': 3,
                'wiki_links': ['Machine_learning']
            }
        ]
    }
    
    segments = parse_conversation(conv_data)
    
    assert len(segments) == 2
    assert segments[0]['conversation_id'] == 'test123'
    assert segments[0]['turn_id'] == 0
    assert segments[0]['position'] == 0
    assert segments[0]['is_first'] == 1
    assert segments[0]['is_last'] == 0
    assert segments[1]['has_wiki_links'] == 1
    assert segments[1]['num_wiki_links'] == 1


def test_load_jsonl(tmp_path):
    """Test JSONL file loading"""
    # Create temporary JSONL file
    test_file = tmp_path / "test.jsonl"
    test_data = [
        {'key': 'value1'},
        {'key': 'value2'}
    ]
    
    with open(test_file, 'w') as f:
        for item in test_data:
            f.write(json.dumps(item) + '\n')
    
    loaded_data = load_jsonl(str(test_file))
    
    assert len(loaded_data) == 2
    assert loaded_data[0]['key'] == 'value1'
    assert loaded_data[1]['key'] == 'value2'

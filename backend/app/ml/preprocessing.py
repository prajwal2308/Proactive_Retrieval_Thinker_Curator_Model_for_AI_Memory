#!/usr/bin/env python3
"""Preprocessing module for ProCIS dataset"""
import json
import pandas as pd
import argparse
from pathlib import Path
from typing import List, Dict, Any, Iterator
import logging
import sys
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def count_lines(file_path: str) -> int:
    """Count lines in file efficiently"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)
    except Exception as e:
        logger.warning(f"Could not count lines: {e}")
        return 0


def stream_jsonl(file_path: str) -> Iterator[Dict[Any, Any]]:
    """Stream JSONL file line by line (memory efficient)"""
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON line: {e}")
                    continue


def parse_conversation(conv_data: Dict[Any, Any]) -> List[Dict[str, Any]]:
    """Parse a single conversation into segments
    
    Args:
        conv_data: Dictionary containing 'post' and 'thread' keys, or alternative formats
    
    Returns:
        List of parsed segments with features
    """
    segments = []
    
    # Handle different data formats
    if 'post' in conv_data and 'thread' in conv_data:
        # Standard ProCIS format: {post: {...}, thread: [...]}
    conversation_id = conv_data['post']['id']
    thread = conv_data.get('thread', [])
    elif 'id' in conv_data and 'contents' in conv_data:
        # Alternative format: {id: "...", contents: "...", wiki: "..."}
        # This appears to be Wikipedia/article format, not conversation format
        logger.warning(f"Skipping non-conversation format entry (id: {conv_data.get('id')}). "
                      f"Expected format: {{'post': {{...}}, 'thread': [...]}}. "
                      f"Use dev.jsonl or test.jsonl for conversation data.")
        return []  # Skip this entry
    else:
        # Unknown format
        logger.warning(f"Unknown data format. Keys: {list(conv_data.keys())}. Skipping.")
        return []
    
    # Process each turn in the thread
    for turn_id, turn in enumerate(thread):
        segment = {
            'conversation_id': conversation_id,
            'turn_id': turn_id,
            'segment_text': turn.get('text', ''),
            'author': turn.get('author', ''),
            'score': turn.get('score', 0),
            'position': turn_id,  # Positional feature
            'position_normalized': turn_id / max(len(thread) - 1, 1),  # Normalized position
            'is_first': 1 if turn_id == 0 else 0,
            'is_last': 1 if turn_id == len(thread) - 1 else 0,
            'thread_length': len(thread),
            'has_wiki_links': 1 if turn.get('wiki_links') else 0,
            'num_wiki_links': len(turn.get('wiki_links', [])),
            'text_length': len(turn.get('text', '')),
            'label': 0  # Placeholder - will be set based on actual labels if available
        }
        
        # Add metadata
        segment['metadata'] = {
            'post_title': conv_data['post'].get('title', ''),
            'subreddit': conv_data['post'].get('subreddit', ''),
            'post_score': conv_data['post'].get('score', 0)
        }
        
        segments.append(segment)
    
    return segments


def preprocess_dataset(
    jsonl_path: str,
    output_path: str,
    label_key: str = 'label',
    chunk_size: int = 10000
) -> pd.DataFrame:
    """Preprocess JSONL dataset to CSV using streaming (memory efficient)
    
    Args:
        jsonl_path: Path to input JSONL file
        output_path: Path to output CSV file
        label_key: Key name for label in data (if available)
        chunk_size: Number of segments to accumulate before writing to CSV
    
    Returns:
        Processed DataFrame
    """
    logger.info(f"Processing data from {jsonl_path}")
    
    # Count total lines for progress bar
    total_lines = count_lines(jsonl_path)
    logger.info(f"Found {total_lines:,} conversations to process")
    
    all_segments = []
    total_conversations = 0
    total_segments = 0
    chunks_written = 0
    write_header = True
    
    # Stream and process line by line
    with tqdm(total=total_lines, desc="Processing conversations", unit="conv") as pbar:
        for conv in stream_jsonl(jsonl_path):
        segments = parse_conversation(conv)
        all_segments.extend(segments)
            total_conversations += 1
            total_segments += len(segments)
            
            # Write in chunks to avoid memory issues
            if len(all_segments) >= chunk_size:
                df_chunk = pd.DataFrame(all_segments)
                df_chunk.to_csv(
                    output_path,
                    mode='a' if chunks_written > 0 else 'w',
                    header=write_header,
                    index=False
                )
                chunks_written += 1
                write_header = False
                all_segments = []  # Clear memory
                pbar.set_postfix({
                    'convs': total_conversations,
                    'segments': total_segments,
                    'chunks': chunks_written
                })
            
            pbar.update(1)
    
    # Write remaining segments
    if all_segments:
        df_chunk = pd.DataFrame(all_segments)
        df_chunk.to_csv(
            output_path,
            mode='a' if chunks_written > 0 else 'w',
            header=write_header,
            index=False
        )
        chunks_written += 1
    
    logger.info(f"Processed {total_conversations:,} conversations → {total_segments:,} segments")
    logger.info(f"Saved to {output_path} in {chunks_written} chunk(s)")
    
    # Load final CSV to return DataFrame (optional, can be memory intensive)
    try:
        df = pd.read_csv(output_path)
        logger.info(f"Final CSV has {len(df):,} rows")
    return df
    except Exception as e:
        logger.warning(f"Could not load final CSV: {e}")
        return pd.DataFrame()


def main():
    """Main preprocessing script"""
    parser = argparse.ArgumentParser(description='Preprocess ProCIS dataset')
    parser.add_argument('--train', type=str, required=True, help='Path to train.jsonl')
    parser.add_argument('--dev', type=str, required=True, help='Path to dev.jsonl')
    parser.add_argument('--test', type=str, default=None, help='Path to test.jsonl (optional)')
    parser.add_argument('--outdir', type=str, required=True, help='Output directory')
    
    args = parser.parse_args()
    
    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Process datasets
    logger.info("\n=== Processing Training Data ===")
    train_df = preprocess_dataset(args.train, outdir / 'train.csv')
    
    logger.info("\n=== Processing Dev Data ===")
    dev_df = preprocess_dataset(args.dev, outdir / 'dev.csv')
    
    if args.test:
        logger.info("\n=== Processing Test Data ===")
        test_df = preprocess_dataset(args.test, outdir / 'test.csv')
    
    logger.info("\n=== Preprocessing Complete ===")
    logger.info(f"Train samples: {len(train_df)}")
    logger.info(f"Dev samples: {len(dev_df)}")
    if args.test:
        logger.info(f"Test samples: {len(test_df)}")


if __name__ == '__main__':
    main()

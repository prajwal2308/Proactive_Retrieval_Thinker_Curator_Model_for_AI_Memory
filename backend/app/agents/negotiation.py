"""Negotiation module for Thinker-Curator consensus"""
import logging
import asyncio
from typing import Tuple
from enum import Enum

from app.database.models import DecisionType, NegotiationStrategy
from app.config import (
    THINKER_WEIGHT,
    CURATOR_WEIGHT,
    CONFIDENCE_MARGIN_THRESHOLD,
    STORE_THRESHOLD,
    SUMMARIZE_THRESHOLD_LOW,
    SUMMARIZE_THRESHOLD_HIGH,
    EMERGENT_LLM_KEY,
    LLM_MODEL,
    LLM_PROVIDER
)

logger = logging.getLogger(__name__)


class Negotiator:
    """Negotiator handles consensus between Thinker and Curator agents"""
    
    def __init__(self):
        """Initialize negotiator"""
        self.llm_available = bool(EMERGENT_LLM_KEY)
        if self.llm_available:
            logger.info("LLM debate capability available")
    
    def negotiate(
        self,
        thinker_score: float,
        thinker_confidence: float,
        thinker_explain: str,
        curator_score: float,
        curator_confidence: float,
        curator_explain: str,
        strategy: NegotiationStrategy = NegotiationStrategy.WEIGHTED,
        weights: dict = None,
        is_user_message: bool = False,
        text: str = ""
    ) -> Tuple[float, DecisionType, str]:
        """Negotiate between Thinker and Curator scores
        
        Args:
            thinker_score: Semantic importance score [0, 1]
            thinker_confidence: Thinker's confidence
            thinker_explain: Thinker's explanation
            curator_score: Practical relevance score [0, 1]
            curator_confidence: Curator's confidence
            curator_explain: Curator's explanation
            strategy: Negotiation strategy to use
            weights: Optional custom weights for weighted strategy
        
        Returns:
            Tuple of (final_score, decision, rationale)
        """
        if strategy == NegotiationStrategy.WEIGHTED:
            return self._weighted_average(
                thinker_score, curator_score,
                thinker_explain, curator_explain,
                weights,
                is_user_message,
                text
            )
        
        elif strategy == NegotiationStrategy.CONFIDENCE:
            return self._confidence_arbitration(
                thinker_score, thinker_confidence, thinker_explain,
                curator_score, curator_confidence, curator_explain
            )
        
        elif strategy == NegotiationStrategy.LLM_DEBATE:
            # LLM debate is async, so we'll call it synchronously here
            # In production, you might want to make the whole negotiation async
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            return loop.run_until_complete(
                self._llm_debate(
                    thinker_score, thinker_explain,
                    curator_score, curator_explain
                )
            )
        
        else:
            logger.warning(f"Unknown strategy {strategy}, using weighted average")
            return self._weighted_average(
                thinker_score, curator_score,
                thinker_explain, curator_explain,
                weights
            )
    
    def _calibrate_scores(
        self,
        thinker_score: float,
        curator_score: float
    ) -> Tuple[float, float]:
        """Calibrate scores to reduce extreme gaps while preserving relative differences
        
        When scores are very different (>0.5 gap), apply calibration to bring them
        closer together while maintaining their relative order and meaning.
        
        Args:
            thinker_score: Original Thinker score [0, 1]
            curator_score: Original Curator score [0, 1]
        
        Returns:
            Tuple of (calibrated_thinker_score, calibrated_curator_score)
        """
        score_diff = abs(thinker_score - curator_score)
        
        # Only calibrate if gap is large (>0.5)
        if score_diff > 0.5:
            # Calculate midpoint
            midpoint = (thinker_score + curator_score) / 2
            
            # Compression factor: bring scores 30% closer to midpoint
            # This reduces gap while preserving relative order
            compression = 0.3
            
            # Calibrate towards midpoint
            calibrated_thinker = thinker_score + (midpoint - thinker_score) * compression
            calibrated_curator = curator_score + (midpoint - curator_score) * compression
            
            # Ensure scores stay in [0, 1]
            calibrated_thinker = max(0.0, min(1.0, calibrated_thinker))
            calibrated_curator = max(0.0, min(1.0, calibrated_curator))
            
            logger.info(
                f"Score calibration applied: Thinker {thinker_score:.3f} → {calibrated_thinker:.3f}, "
                f"Curator {curator_score:.3f} → {calibrated_curator:.3f} "
                f"(gap reduced from {score_diff:.3f} to {abs(calibrated_thinker - calibrated_curator):.3f})"
            )
            
            return calibrated_thinker, calibrated_curator
        
        # No calibration needed
        return thinker_score, curator_score
    
    def _weighted_average(
        self,
        thinker_score: float,
        curator_score: float,
        thinker_explain: str,
        curator_explain: str,
        weights: dict = None,
        is_user_message: bool = False,
        text: str = ""
    ) -> Tuple[float, DecisionType, str]:
        """Weighted average negotiation strategy"""
        # Calibrate scores to reduce extreme gaps
        calibrated_thinker, calibrated_curator = self._calibrate_scores(
            thinker_score, curator_score
        )
        
        # Use custom weights if provided, otherwise use config defaults
        if weights:
            w_t = weights.get('thinker', THINKER_WEIGHT)
            w_c = weights.get('curator', CURATOR_WEIGHT)
            # Normalize weights
            total = w_t + w_c
            w_t, w_c = w_t / total, w_c / total
        else:
            w_t, w_c = THINKER_WEIGHT, CURATOR_WEIGHT
        
        # Compute weighted average using calibrated scores
        final_score = w_t * calibrated_thinker + w_c * calibrated_curator
        
        # Production enhancement: Boost for factual content in user messages
        has_factual = False
        factual_boost = 0.0
        if is_user_message and text:
            from app.utils.factual_detection import detect_factual_content
            has_factual, factual_boost = detect_factual_content(text)
            if factual_boost > 0:
                final_score = min(1.0, final_score + factual_boost)
                logger.info(f"Applied factual content boost: +{factual_boost:.3f} (indicators detected)")
        
        # Make decision based on thresholds (with user message and factual content awareness)
        decision = self._score_to_decision(final_score, is_user_message, has_factual)
        
        # Generate rationale (show original scores, but note calibration and boosts if applied)
        score_diff = abs(thinker_score - curator_score)
        boost_note = f" (factual boost: +{factual_boost:.2f})" if factual_boost > 0 else ""
        
        if score_diff > 0.5:
            rationale = (
                f"Weighted consensus (Thinker: {w_t:.1%}, Curator: {w_c:.1%}). "
                f"Thinker scored {thinker_score:.2f} (semantic, calibrated to {calibrated_thinker:.2f}), "
                f"Curator scored {curator_score:.2f} (practical, calibrated to {calibrated_curator:.2f}). "
                f"Final score: {final_score:.2f}{boost_note} → {decision.value}"
            )
        else:
            rationale = (
                f"Weighted consensus (Thinker: {w_t:.1%}, Curator: {w_c:.1%}). "
                f"Thinker scored {thinker_score:.2f} (semantic), "
                f"Curator scored {curator_score:.2f} (practical). "
                f"Final score: {final_score:.2f}{boost_note} → {decision.value}"
            )
        
        logger.info(rationale)
        return final_score, decision, rationale
    
    def _confidence_arbitration(
        self,
        thinker_score: float,
        thinker_confidence: float,
        thinker_explain: str,
        curator_score: float,
        curator_confidence: float,
        curator_explain: str
    ) -> Tuple[float, DecisionType, str]:
        """Confidence-based arbitration strategy
        
        If one agent is significantly more confident, adopt its decision
        """
        confidence_diff = abs(thinker_confidence - curator_confidence)
        
        if confidence_diff > CONFIDENCE_MARGIN_THRESHOLD:
            # One agent is significantly more confident
            if thinker_confidence > curator_confidence:
                final_score = thinker_score
                decision = self._score_to_decision(final_score)
                rationale = (
                    f"Thinker's high confidence ({thinker_confidence:.2f}) "
                    f"dominates. Score: {final_score:.2f} → {decision.value}. "
                    f"Reason: {thinker_explain}"
                )
            else:
                final_score = curator_score
                decision = self._score_to_decision(final_score)
                rationale = (
                    f"Curator's high confidence ({curator_confidence:.2f}) "
                    f"dominates. Score: {final_score:.2f} → {decision.value}. "
                    f"Reason: {curator_explain}"
                )
        else:
            # Confidence is similar, use weighted average
            final_score = (thinker_score + curator_score) / 2
            decision = self._score_to_decision(final_score)
            rationale = (
                f"Similar confidence levels ({thinker_confidence:.2f} vs {curator_confidence:.2f}), "
                f"using balanced average. Score: {final_score:.2f} → {decision.value}"
            )
        
        logger.info(rationale)
        return final_score, decision, rationale
    
    async def _llm_debate(
        self,
        thinker_score: float,
        thinker_explain: str,
        curator_score: float,
        curator_explain: str
    ) -> Tuple[float, DecisionType, str]:
        """LLM-based debate strategy
        
        Uses an LLM to synthesize both agents' perspectives
        """
        if not self.llm_available:
            logger.warning("LLM not available, falling back to weighted average")
            return self._weighted_average(
                thinker_score, curator_score,
                thinker_explain, curator_explain,
                None
            )
        
        try:
            from emergentintegrations.llm.chat import LlmChat, UserMessage
            
            # Create debate prompt
            debate_prompt = f"""You are mediating between two AI agents evaluating whether to store a memory:

THINKER (Semantic Analysis):
- Score: {thinker_score:.2f}
- Reasoning: {thinker_explain}

CURATOR (Practical Analysis):
- Score: {curator_score:.2f}
- Reasoning: {curator_explain}

Provide a final decision score between 0 and 1, where:
- 0.0-0.4: Discard (not important)
- 0.4-0.7: Summarize (moderate importance)
- 0.7-1.0: Store (high importance)

Respond in this exact format:
SCORE: <number>
DECISION: <store/summarize/discard>
RATIONALE: <brief explanation>"""
            
            # Initialize LLM chat
            chat = LlmChat(
                api_key=EMERGENT_LLM_KEY,
                session_id="negotiation",
                system_message="You are an expert at synthesizing multiple perspectives for decision-making."
            )
            chat.with_model(LLM_PROVIDER, LLM_MODEL)
            
            # Get LLM response
            response = await chat.send_message(UserMessage(text=debate_prompt))
            
            # Parse response
            final_score, decision, rationale = self._parse_llm_response(
                response,
                thinker_score,
                curator_score
            )
            
            logger.info(f"LLM debate result: {final_score:.2f} → {decision.value}")
            return final_score, decision, rationale
            
        except Exception as e:
            logger.error(f"LLM debate failed: {e}, falling back to weighted average")
            return self._weighted_average(
                thinker_score, curator_score,
                thinker_explain, curator_explain,
                None
            )
    
    def _parse_llm_response(
        self,
        response: str,
        thinker_score: float,
        curator_score: float
    ) -> Tuple[float, DecisionType, str]:
        """Parse LLM response to extract score, decision, and rationale"""
        try:
            lines = response.strip().split('\n')
            score_line = [l for l in lines if l.startswith('SCORE:')][0]
            decision_line = [l for l in lines if l.startswith('DECISION:')][0]
            rationale_line = [l for l in lines if l.startswith('RATIONALE:')][0]
            
            # Extract values
            final_score = float(score_line.split('SCORE:')[1].strip())
            decision_str = decision_line.split('DECISION:')[1].strip().lower()
            rationale = rationale_line.split('RATIONALE:')[1].strip()
            
            # Map decision string to enum
            if decision_str == 'store':
                decision = DecisionType.STORE
            elif decision_str == 'summarize':
                decision = DecisionType.SUMMARIZE
            else:
                decision = DecisionType.DISCARD
            
            # Add LLM note to rationale
            rationale = f"LLM synthesis: {rationale}"
            
            return final_score, decision, rationale
            
        except Exception as e:
            logger.warning(f"Failed to parse LLM response: {e}. Using fallback.")
            # Fallback to average
            final_score = (thinker_score + curator_score) / 2
            decision = self._score_to_decision(final_score)
            rationale = f"LLM debate synthesis (score: {final_score:.2f})"
            return final_score, decision, rationale
    
    def _score_to_decision(self, score: float, is_user_message: bool = False, has_factual_content: bool = False) -> DecisionType:
        """Convert score to decision based on thresholds
        
        Args:
            score: Final score [0, 1]
            is_user_message: Whether this is a user message (vs AI response)
            has_factual_content: Whether message contains factual information (dates, events, etc.)
        """
        # Production enhancement: Lower threshold for user messages with factual content
        if is_user_message and has_factual_content:
            # More lenient threshold for factual user messages
            store_threshold = max(0.35, STORE_THRESHOLD - 0.15)  # Lower by 0.15, but not below 0.35
            if score >= store_threshold:
                return DecisionType.STORE
            elif score >= SUMMARIZE_THRESHOLD_LOW - 0.1:
                return DecisionType.SUMMARIZE
            else:
                return DecisionType.DISCARD
        elif is_user_message:
            # Slightly lower threshold for all user messages
            store_threshold = max(0.4, STORE_THRESHOLD - 0.1)  # Lower by 0.1
            if score >= store_threshold:
                return DecisionType.STORE
            elif score >= SUMMARIZE_THRESHOLD_LOW:
                return DecisionType.SUMMARIZE
            else:
                return DecisionType.DISCARD
        else:
            # Standard thresholds for AI responses
            if score >= STORE_THRESHOLD:
                return DecisionType.STORE
            elif score >= SUMMARIZE_THRESHOLD_LOW:
                return DecisionType.SUMMARIZE
            else:
                return DecisionType.DISCARD

export interface ThinkerResponse {
    thinker_score: number;
    confidence: number;
    explain: string;
}

export interface CuratorResponse {
    curator_score: number;
    confidence: number;
    explain: string;
}

export type DecisionType = "store" | "discard" | "summarize";
export const DecisionType = {
    STORE: "store" as DecisionType,
    DISCARD: "discard" as DecisionType,
    SUMMARIZE: "summarize" as DecisionType
};

export type NegotiationStrategy = "weighted" | "threshold" | "llm_debate";
export const NegotiationStrategy = {
    WEIGHTED: "weighted" as NegotiationStrategy,
    THRESHOLD: "threshold" as NegotiationStrategy,
    LLM_DEBATE: "llm_debate" as NegotiationStrategy
};

export interface NegotiationResponse {
    thinker_score: number;
    curator_score: number;
    final_score: number;
    decision: DecisionType;
    rationale: string;
    strategy_used: string;
    llm_response?: string;  // AI-generated response
}

export interface MemoryDocument {
    id?: string; // MongoDB _id is usually mapped to id in frontend
    _id?: string;
    memory_id?: string; // Backend memory_id field
    conversation_id: string;
    turn_id: string | number;
    text: string;
    thinker_score: number;
    curator_score: number;
    final_score: number;
    decision: DecisionType;
    rationale: string;
    metadata?: Record<string, any>;
    created_at?: string;
    timestamp?: string | Date; // Backend timestamp field
}

export interface MemoryListResponse {
    memories: MemoryDocument[];
    total: number;
    page: number;
    page_size: number;
}

export interface NegotiationRequest {
    text: string;
    strategy?: NegotiationStrategy;
    weights?: {
        thinker: number;
        curator: number;
    };
}

export interface MemoryStoreRequest {
    conversation_id: string;
    turn_id: string;
    text: string;
    metadata?: Record<string, any>;
}

export interface ProactiveRetrievalRequest {
    context: string;
    conversation_id?: string;
    top_k?: number;
    min_score?: number;
}

export interface RetrievedMemory {
    memory: MemoryDocument;
    relevance_score: number;
    thinker_relevance: number;
    curator_relevance: number;
    explanation: string;
}

// Re-export for convenience
export type { RetrievedMemory as RetrievedMemoryType };

export interface ProactiveRetrievalResponse {
    memories: RetrievedMemory[];
    context: string;
    total_available: number;
    retrieved_count: number;
}

export interface MemoryStoreResponse {
    status: string;
    memory_id: string;
    is_duplicate?: boolean;
    message?: string;
}

// LLM Proxy Response interface for comparison page
export interface LLMProxyResponse {
    llm_response: string;
    enriched_context: string;
    retrieved_memories: Array<{
        memory_id: string;
        text: string;
        relevance_score: number;
        thinker_relevance: number;
        curator_relevance: number;
        decision?: string;
        timestamp?: string;
    }>;
    memory_count: number;
    context_length: number;
    salience_analysis?: {
        thinker_score: number;
        curator_score: number;
        final_score: number;
        decision: string;
        rationale: string;
    };
    direct_api_comparison: {
        direct_api_context_length: number;
        enriched_context_length: number;
        context_expansion_ratio: number;
        direct_tokens_approx: number;
        enriched_tokens_approx: number;
        additional_tokens: number;
        memories_used: number;
        value_proposition: string;
    };
}


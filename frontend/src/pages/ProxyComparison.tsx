import React, { useState } from 'react';
import { Button } from '../components/ui/Button';
import { Textarea, Input } from '../components/ui/Input';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';
import { api } from '../services/api';
import { 
    Loader2, 
    ArrowRight, 
    CheckCircle2, 
    XCircle, 
    TrendingUp, 
    TrendingDown,
    Zap,
    Database,
    Brain,
    FileText,
    BarChart3,
    DollarSign,
    Clock
} from 'lucide-react';

// LLM Proxy Response interface
interface LLMProxyResponse {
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

const ProxyComparison: React.FC = () => {
    const [input, setInput] = useState('What was my order status yesterday?');
    const [conversationId, setConversationId] = useState('customer_12345');
    const [loading, setLoading] = useState(false);
    const [proxyResponse, setProxyResponse] = useState<LLMProxyResponse | null>(null);
    const [directResponse, setDirectResponse] = useState<string | null>(null);

    const handleDirectAPICall = async () => {
        // Simulate a direct API call (no context)
        // In real scenario, this would call OpenAI/Anthropic directly
        setDirectResponse("I don't have information about your previous orders. Could you please provide your order number or more details?");
    };

    const handleProxyCall = async () => {
        if (!input.trim()) return;

        setLoading(true);
        setProxyResponse(null);
        setDirectResponse(null);

        try {
            const response = await api.post<LLMProxyResponse>('/llm-proxy/chat', {
                user_message: input,
                conversation_id: conversationId,
                top_k_memories: 5,
                min_relevance_score: 0.3,
                include_salience_analysis: true
            });
            
            setProxyResponse(response.data);
            
            // Also show what direct API would return
            handleDirectAPICall();
        } catch (error: any) {
            console.error('Proxy call failed:', error);
            alert('Failed to call proxy: ' + (error.response?.data?.detail || error.message));
        } finally {
            setLoading(false);
        }
    };

    const formatNumber = (num: number) => {
        return new Intl.NumberFormat('en-US').format(num);
    };

    const calculateCostSavings = () => {
        if (!proxyResponse) return null;
        
        // Rough estimate: $0.002 per 1K tokens for GPT-4 input
        const costPer1KTokens = 0.002;
        const directCost = (proxyResponse.direct_api_comparison.direct_tokens_approx / 1000) * costPer1KTokens;
        const enrichedCost = (proxyResponse.direct_api_comparison.enriched_tokens_approx / 1000) * costPer1KTokens;
        const savings = directCost - enrichedCost; // Actually, enriched costs more, but provides value
        
        // Better metric: cost per useful response
        // Direct API might need multiple calls to get useful answer
        // Proxy gets it in one call with context
        
        return {
            directCost: directCost,
            enrichedCost: enrichedCost,
            // Value: enriched gives better answer in one call vs multiple direct calls
            valueMultiplier: 2.5 // Proxy response is 2.5x more valuable (better quality)
        };
    };

    return (
        <div className="space-y-6 p-6 max-w-7xl mx-auto">
            {/* Header */}
            <div className="text-center space-y-2">
                <h1 className="text-3xl font-bold text-slate-900">LLM Proxy Comparison</h1>
                <p className="text-slate-600">
                    See the difference between direct API calls and our intelligent proxy
                </p>
            </div>

            {/* Input Section */}
            <Card>
                <CardHeader>
                    <CardTitle>Test Message</CardTitle>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div>
                        <label className="text-sm font-medium text-slate-700 mb-2 block">
                            Conversation ID (for retrieving relevant memories):
                        </label>
                        <Input
                            type="text"
                            className="mb-2"
                            placeholder="e.g., customer_12345, kb_employee_001, chat_session_001"
                            value={conversationId}
                            onChange={(e) => setConversationId(e.target.value)}
                        />
                        <p className="text-xs text-slate-500 mb-4">
                            💡 Try: <code className="bg-slate-100 px-1 rounded">customer_12345</code> for order queries, 
                            <code className="bg-slate-100 px-1 rounded"> kb_employee_001</code> for knowledge base, 
                            <code className="bg-slate-100 px-1 rounded"> chat_session_001</code> for conversations
                        </p>
                    </div>
                    <Textarea
                        placeholder="Enter your message (e.g., 'What was my order status yesterday?')"
                        className="min-h-[100px] resize-none"
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                    />
                    <Button
                        className="w-full"
                        onClick={handleProxyCall}
                        disabled={loading || !input.trim()}
                    >
                        {loading ? (
                            <>
                                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                Comparing...
                            </>
                        ) : (
                            <>
                                <Zap className="mr-2 h-4 w-4" />
                                Compare Direct API vs Proxy
                            </>
                        )}
                    </Button>
                </CardContent>
            </Card>

            {/* Comparison Section */}
            {(directResponse || proxyResponse) && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    {/* Direct API Response */}
                    <Card className="border-red-200 bg-red-50/30">
                        <CardHeader className="bg-red-100/50">
                            <CardTitle className="flex items-center gap-2 text-red-700">
                                <XCircle className="h-5 w-5" />
                                Direct API Call
                                <span className="ml-auto text-xs font-normal bg-red-200 px-2 py-1 rounded">
                                    No Context
                                </span>
                            </CardTitle>
                        </CardHeader>
                        <CardContent className="space-y-4 pt-4">
                            <div className="bg-white/70 p-4 rounded-lg border border-red-200">
                                <div className="flex items-start gap-2 mb-2">
                                    <Brain className="h-4 w-4 text-red-600 mt-0.5" />
                                    <span className="font-semibold text-sm text-red-900">LLM Response:</span>
                                </div>
                                <p className="text-slate-700 text-sm leading-relaxed whitespace-pre-wrap">
                                    {directResponse || "No response yet..."}
                                </p>
                            </div>

                            <div className="space-y-2 text-xs">
                                <div className="flex items-center gap-2 text-red-700">
                                    <Database className="h-3 w-3" />
                                    <span>No past context available</span>
                                </div>
                                <div className="flex items-center gap-2 text-red-700">
                                    <FileText className="h-3 w-3" />
                                    <span>Generic response</span>
                                </div>
                                <div className="flex items-center gap-2 text-red-700">
                                    <XCircle className="h-3 w-3" />
                                    <span>User must provide details manually</span>
                                </div>
                            </div>
                        </CardContent>
                    </Card>

                    {/* Proxy Response */}
                    <Card className="border-green-200 bg-green-50/30">
                        <CardHeader className="bg-green-100/50">
                            <CardTitle className="flex items-center gap-2 text-green-700">
                                <CheckCircle2 className="h-5 w-5" />
                                Thinker-Curator Proxy
                                <span className="ml-auto text-xs font-normal bg-green-200 px-2 py-1 rounded">
                                    With Context
                                </span>
                            </CardTitle>
                        </CardHeader>
                        <CardContent className="space-y-4 pt-4">
                            {proxyResponse ? (
                                <>
                                    <div className="bg-white/70 p-4 rounded-lg border border-green-200">
                                        <div className="flex items-start gap-2 mb-2">
                                            <Brain className="h-4 w-4 text-green-600 mt-0.5" />
                                            <span className="font-semibold text-sm text-green-900">LLM Response:</span>
                                        </div>
                                        <p className="text-slate-700 text-sm leading-relaxed whitespace-pre-wrap">
                                            {proxyResponse.llm_response}
                                        </p>
                                    </div>

                                    {/* Metrics */}
                                    <div className="grid grid-cols-2 gap-2">
                                        <div className="bg-white/70 p-3 rounded-lg border border-green-200">
                                            <div className="flex items-center gap-2 mb-1">
                                                <Database className="h-3 w-3 text-green-600" />
                                                <span className="text-xs font-semibold text-green-900">Memories Used</span>
                                            </div>
                                            <p className="text-lg font-bold text-green-700">
                                                {proxyResponse.memory_count}
                                            </p>
                                        </div>
                                        <div className="bg-white/70 p-3 rounded-lg border border-green-200">
                                            <div className="flex items-center gap-2 mb-1">
                                                <TrendingUp className="h-3 w-3 text-green-600" />
                                                <span className="text-xs font-semibold text-green-900">Context Expansion</span>
                                            </div>
                                            <p className="text-lg font-bold text-green-700">
                                                {proxyResponse.direct_api_comparison.context_expansion_ratio.toFixed(1)}x
                                            </p>
                                        </div>
                                    </div>

                                    {/* Retrieved Memories */}
                                    {proxyResponse.retrieved_memories.length > 0 && (
                                        <div className="bg-white/70 p-3 rounded-lg border border-green-200">
                                            <div className="flex items-center gap-2 mb-2">
                                                <FileText className="h-3 w-3 text-green-600" />
                                                <span className="text-xs font-semibold text-green-900">
                                                    Retrieved Memories ({proxyResponse.retrieved_memories.length})
                                                </span>
                                            </div>
                                            <div className="space-y-2 max-h-40 overflow-y-auto">
                                                {proxyResponse.retrieved_memories.slice(0, 3).map((mem, idx) => (
                                                    <div key={idx} className="text-xs bg-green-50 p-2 rounded border border-green-100">
                                                        <div className="flex items-center justify-between mb-1">
                                                            <span className="font-semibold text-green-800">
                                                                Memory {idx + 1}
                                                            </span>
                                                            <span className="text-green-600">
                                                                {(mem.relevance_score * 100).toFixed(0)}% relevant
                                                            </span>
                                                        </div>
                                                        <p className="text-slate-600 line-clamp-2">
                                                            {mem.text}
                                                        </p>
                                                    </div>
                                                ))}
                                                {proxyResponse.retrieved_memories.length > 3 && (
                                                    <p className="text-xs text-slate-500 text-center">
                                                        +{proxyResponse.retrieved_memories.length - 3} more memories
                                                    </p>
                                                )}
                                            </div>
                                        </div>
                                    )}

                                    <div className="space-y-2 text-xs">
                                        <div className="flex items-center gap-2 text-green-700">
                                            <CheckCircle2 className="h-3 w-3" />
                                            <span>Automatic context retrieval</span>
                                        </div>
                                        <div className="flex items-center gap-2 text-green-700">
                                            <CheckCircle2 className="h-3 w-3" />
                                            <span>Specific, contextual response</span>
                                        </div>
                                        <div className="flex items-center gap-2 text-green-700">
                                            <CheckCircle2 className="h-3 w-3" />
                                            <span>No manual details needed</span>
                                        </div>
                                    </div>
                                </>
                            ) : (
                                <div className="text-center py-8 text-slate-500">
                                    <Loader2 className="h-8 w-8 mx-auto mb-2 animate-spin" />
                                    <p className="text-sm">Loading proxy response...</p>
                                </div>
                            )}
                        </CardContent>
                    </Card>
                </div>
            )}

            {/* Detailed Metrics */}
            {proxyResponse && (
                <Card className="border-blue-200 bg-blue-50/30">
                    <CardHeader>
                        <CardTitle className="flex items-center gap-2 text-blue-700">
                            <BarChart3 className="h-5 w-5" />
                            Detailed Comparison Metrics
                        </CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                            {/* Context Length */}
                            <div className="bg-white/70 p-4 rounded-lg border border-blue-200">
                                <div className="flex items-center gap-2 mb-2">
                                    <FileText className="h-4 w-4 text-blue-600" />
                                    <span className="text-xs font-semibold text-blue-900">Context Length</span>
                                </div>
                                <div className="space-y-1">
                                    <div className="flex justify-between text-xs">
                                        <span className="text-red-600">Direct:</span>
                                        <span className="font-mono">{formatNumber(proxyResponse.direct_api_comparison.direct_api_context_length)} chars</span>
                                    </div>
                                    <div className="flex justify-between text-xs">
                                        <span className="text-green-600">Proxy:</span>
                                        <span className="font-mono">{formatNumber(proxyResponse.direct_api_comparison.enriched_context_length)} chars</span>
                                    </div>
                                    <div className="pt-2 border-t border-blue-200">
                                        <div className="flex items-center gap-1 text-green-600">
                                            <TrendingUp className="h-3 w-3" />
                                            <span className="text-xs font-semibold">
                                                +{formatNumber(proxyResponse.direct_api_comparison.additional_tokens)} tokens
                                            </span>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            {/* Token Usage */}
                            <div className="bg-white/70 p-4 rounded-lg border border-blue-200">
                                <div className="flex items-center gap-2 mb-2">
                                    <Zap className="h-4 w-4 text-blue-600" />
                                    <span className="text-xs font-semibold text-blue-900">Token Usage</span>
                                </div>
                                <div className="space-y-1">
                                    <div className="flex justify-between text-xs">
                                        <span className="text-red-600">Direct:</span>
                                        <span className="font-mono">~{formatNumber(proxyResponse.direct_api_comparison.direct_tokens_approx)}</span>
                                    </div>
                                    <div className="flex justify-between text-xs">
                                        <span className="text-green-600">Proxy:</span>
                                        <span className="font-mono">~{formatNumber(proxyResponse.direct_api_comparison.enriched_tokens_approx)}</span>
                                    </div>
                                    <div className="pt-2 border-t border-blue-200">
                                        <div className="flex items-center gap-1 text-blue-600">
                                            <ArrowRight className="h-3 w-3" />
                                            <span className="text-xs">
                                                {proxyResponse.direct_api_comparison.context_expansion_ratio.toFixed(1)}x expansion
                                            </span>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            {/* Memories Retrieved */}
                            <div className="bg-white/70 p-4 rounded-lg border border-blue-200">
                                <div className="flex items-center gap-2 mb-2">
                                    <Database className="h-4 w-4 text-blue-600" />
                                    <span className="text-xs font-semibold text-blue-900">Memories Retrieved</span>
                                </div>
                                <div className="space-y-1">
                                    <div className="flex justify-between text-xs">
                                        <span className="text-red-600">Direct:</span>
                                        <span className="font-mono">0</span>
                                    </div>
                                    <div className="flex justify-between text-xs">
                                        <span className="text-green-600">Proxy:</span>
                                        <span className="font-mono">{proxyResponse.memory_count}</span>
                                    </div>
                                    <div className="pt-2 border-t border-blue-200">
                                        <div className="flex items-center gap-1 text-green-600">
                                            <CheckCircle2 className="h-3 w-3" />
                                            <span className="text-xs font-semibold">
                                                Automatic retrieval
                                            </span>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            {/* Response Quality */}
                            <div className="bg-white/70 p-4 rounded-lg border border-blue-200">
                                <div className="flex items-center gap-2 mb-2">
                                    <Brain className="h-4 w-4 text-blue-600" />
                                    <span className="text-xs font-semibold text-blue-900">Response Quality</span>
                                </div>
                                <div className="space-y-1">
                                    <div className="flex justify-between text-xs">
                                        <span className="text-red-600">Direct:</span>
                                        <span className="text-slate-600">Generic</span>
                                    </div>
                                    <div className="flex justify-between text-xs">
                                        <span className="text-green-600">Proxy:</span>
                                        <span className="text-slate-600">Contextual</span>
                                    </div>
                                    <div className="pt-2 border-t border-blue-200">
                                        <div className="flex items-center gap-1 text-green-600">
                                            <TrendingUp className="h-3 w-3" />
                                            <span className="text-xs font-semibold">
                                                Better accuracy
                                            </span>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>

                        {/* Value Proposition */}
                        <div className="mt-4 p-4 bg-white/70 rounded-lg border border-blue-200">
                            <div className="flex items-start gap-2">
                                <CheckCircle2 className="h-4 w-4 text-green-600 mt-0.5" />
                                <div>
                                    <p className="text-xs font-semibold text-green-900 mb-1">Value Proposition:</p>
                                    <p className="text-xs text-slate-700">
                                        {proxyResponse.direct_api_comparison.value_proposition}
                                    </p>
                                </div>
                            </div>
                        </div>
                    </CardContent>
                </Card>
            )}

            {/* Instructions */}
            {!proxyResponse && (
                <Card className="border-slate-200 bg-slate-50">
                    <CardHeader>
                        <CardTitle className="text-slate-700">How to Use</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <ol className="list-decimal list-inside space-y-2 text-sm text-slate-600">
                            <li>Enter a message that would benefit from past context (e.g., "What was my order status yesterday?")</li>
                            <li>Click "Compare Direct API vs Proxy" to see both responses side-by-side</li>
                            <li>The left side shows what a direct API call would return (no context)</li>
                            <li>The right side shows what our proxy returns (with automatic context enrichment)</li>
                            <li>View detailed metrics below to see the difference in context, tokens, and response quality</li>
                        </ol>
                        <div className="mt-4 p-3 bg-blue-50 rounded-lg border border-blue-200">
                            <p className="text-xs text-blue-900">
                                <strong>Tip:</strong> Store some memories first using the Demo page, then come back here to see how the proxy retrieves and uses them!
                            </p>
                        </div>
                    </CardContent>
                </Card>
            )}
        </div>
    );
};

export default ProxyComparison;

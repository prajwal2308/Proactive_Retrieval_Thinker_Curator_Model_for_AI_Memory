import React, { useState, useRef, useEffect } from 'react';
import { Button } from '../components/ui/Button';
import { Textarea, Input } from '../components/ui/Input';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';
import { api } from '../services/api';
import { 
    Loader2, 
    Send,
    CheckCircle2, 
    XCircle, 
    MessageSquare,
    Trash2,
    RefreshCw,
    Code,
    ChevronDown,
    Check
} from 'lucide-react';

interface Message {
    id: string;
    userMessage: string;
    directResponse: string;
    proxyResponse: string;
    proxyMemories: number;
    timestamp: Date;
    directApiResponse?: any; // Raw API response
    proxyApiResponse?: any; // Raw API response
    directContextLength?: number; // Context length for direct API
    proxyContextLength?: number; // Context length for proxy
    storageDecision?: string; // STORE, SUMMARIZE, or DISCARD
    storageScores?: { thinker: number; curator: number; final: number }; // Evaluation scores
    // Detailed metrics
    directContextUsed?: string; // Context used for direct API
    proxyEnrichedContext?: string; // Enriched context for proxy
    retrievedMemories?: Array<{ text: string; relevance_score: number }>; // Retrieved memories
    contextExpansionRatio?: number; // How much context expanded
    additionalTokens?: number; // Additional tokens used
    salienceAnalysis?: {
        thinker_score: number;
        curator_score: number;
        final_score: number;
        decision: string;
        rationale: string;
    };
}

interface LLMProxyResponse {
    llm_response: string;
    enriched_context: string;
    retrieved_memories: Array<{
        memory_id: string;
        text: string;
        relevance_score: number;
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
        context_expansion_ratio: number;
        additional_tokens: number;
    };
    api_response?: any;
}

interface ModelOption {
    value: string;
    label: string;
}

interface AvailableModels {
    models: {
        [provider: string]: ModelOption[];
    };
}

// Metrics Panel Component
const MetricsPanel: React.FC<{ message: Message }> = ({ message }) => {
    return (
        <div className="space-y-2 overflow-y-auto max-h-[calc(100vh-12rem)] pr-1">
            {/* Storage Decision */}
            {message.storageDecision && (
                <Card className="border">
                    <CardHeader className="pb-2 pt-2 px-2">
                        <CardTitle className="text-xs">Storage Decision</CardTitle>
                    </CardHeader>
                    <CardContent className="pt-2 px-2 pb-2">
                        <div className={`text-xs font-semibold px-2 py-1 rounded text-center ${
                            message.storageDecision === 'STORE' ? 'bg-green-100 text-green-800' :
                            message.storageDecision === 'SUMMARIZE' ? 'bg-yellow-100 text-yellow-800' :
                            'bg-red-100 text-red-800'
                        }`}>
                            {message.storageDecision}
                        </div>
                        {message.storageScores && (
                            <div className="mt-2 space-y-1 text-xs">
                                <div className="flex justify-between">
                                    <span className="text-slate-600">Thinker:</span>
                                    <span className="font-medium">{message.storageScores.thinker.toFixed(3)}</span>
                                </div>
                                <div className="flex justify-between">
                                    <span className="text-slate-600">Curator:</span>
                                    <span className="font-medium">{message.storageScores.curator.toFixed(3)}</span>
                                </div>
                                <div className="flex justify-between border-t pt-1">
                                    <span className="text-slate-700 font-semibold">Final:</span>
                                    <span className="font-bold">{message.storageScores.final.toFixed(3)}</span>
                                </div>
                            </div>
                        )}
                    </CardContent>
                </Card>
            )}

            {/* Context Comparison */}
            <Card className="border">
                <CardHeader className="pb-2 pt-2 px-2">
                    <CardTitle className="text-xs">Context Comparison</CardTitle>
                </CardHeader>
                <CardContent className="pt-2 px-2 pb-2 space-y-2">
                    <div className="text-xs">
                        <div className="flex justify-between mb-1">
                            <span className="text-red-600 font-medium">Direct API:</span>
                            <span>{message.directContextLength || 0} {message.directContextUsed?.includes('last_') ? 'messages' : 'chars'}</span>
                        </div>
                        <div className="text-slate-500 text-xs pl-2">
                            {message.directContextUsed || 'No context'}
                        </div>
                    </div>
                    <div className="text-xs">
                        <div className="flex justify-between mb-1">
                            <span className="text-green-600 font-medium">Proxy:</span>
                            <span>{message.proxyContextLength || 0} chars</span>
                        </div>
                        {message.contextExpansionRatio && (
                            <div className="text-slate-500 text-xs pl-2">
                                {message.contextExpansionRatio.toFixed(2)}x expansion
                            </div>
                        )}
                    </div>
                    {message.additionalTokens !== undefined && (
                        <div className="text-xs pt-1 border-t">
                            <span className="text-slate-600">Additional Tokens:</span>
                            <span className="font-medium ml-2">{message.additionalTokens}</span>
                        </div>
                    )}
                </CardContent>
            </Card>

            {/* Retrieved Memories */}
            {message.retrievedMemories && message.retrievedMemories.length > 0 && (
                <Card className="border">
                    <CardHeader className="pb-2 pt-2 px-2">
                        <CardTitle className="text-xs">Retrieved Memories ({message.retrievedMemories.length})</CardTitle>
                    </CardHeader>
                    <CardContent className="pt-2 px-2 pb-2 space-y-2 max-h-60 overflow-y-auto">
                        {message.retrievedMemories.map((mem, idx) => (
                            <div key={idx} className="text-xs p-2 bg-slate-50 rounded border border-slate-200">
                                <div className="flex justify-between mb-1">
                                    <span className="text-slate-600">Relevance:</span>
                                    <span className="font-medium">{mem.relevance_score.toFixed(3)}</span>
                                </div>
                                <div className="text-slate-700 text-xs mt-1 line-clamp-3">
                                    {mem.text}
                                </div>
                            </div>
                        ))}
                    </CardContent>
                </Card>
            )}

            {/* Salience Analysis */}
            {message.salienceAnalysis && (
                <Card className="border">
                    <CardHeader className="pb-2 pt-2 px-2">
                        <CardTitle className="text-xs">Salience Analysis</CardTitle>
                    </CardHeader>
                    <CardContent className="pt-2 px-2 pb-2 space-y-2">
                        <div className="text-xs space-y-1">
                            <div className="flex justify-between">
                                <span className="text-slate-600">Thinker Score:</span>
                                <span className="font-medium">{message.salienceAnalysis.thinker_score.toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between">
                                <span className="text-slate-600">Curator Score:</span>
                                <span className="font-medium">{message.salienceAnalysis.curator_score.toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between border-t pt-1">
                                <span className="text-slate-700 font-semibold">Final Score:</span>
                                <span className="font-bold">{message.salienceAnalysis.final_score.toFixed(3)}</span>
                            </div>
                            <div className="pt-1 border-t">
                                <div className="text-slate-600 mb-1">Decision:</div>
                                <div className="text-xs text-slate-700">{message.salienceAnalysis.decision}</div>
                            </div>
                            {message.salienceAnalysis.rationale && (
                                <div className="pt-1 border-t">
                                    <div className="text-slate-600 mb-1">Rationale:</div>
                                    <div className="text-xs text-slate-700">{message.salienceAnalysis.rationale}</div>
                                </div>
                            )}
                        </div>
                    </CardContent>
                </Card>
            )}

            {/* Memory Statistics */}
            <Card className="border">
                <CardHeader className="pb-2 pt-2 px-2">
                    <CardTitle className="text-xs">Memory Statistics</CardTitle>
                </CardHeader>
                <CardContent className="pt-2 px-2 pb-2">
                    <div className="text-xs space-y-1">
                        <div className="flex justify-between">
                            <span className="text-slate-600">Memories Retrieved:</span>
                            <span className="font-medium">{message.proxyMemories || 0}</span>
                        </div>
                        {message.proxyContextLength && (
                            <div className="flex justify-between">
                                <span className="text-slate-600">Context Length:</span>
                                <span className="font-medium">{message.proxyContextLength} chars</span>
                            </div>
                        )}
                    </div>
                </CardContent>
            </Card>
        </div>
    );
};

// Message component with API response display
const MessageWithApiResponse: React.FC<{ message: Message; idx: number }> = ({ message, idx }) => {
    const [showDirectApi, setShowDirectApi] = useState(true); // Show by default
    const [showProxyApi, setShowProxyApi] = useState(true); // Show by default

    return (
        <div className="space-y-2 animate-in fade-in slide-in-from-bottom-4">
            {/* User Message */}
            <div className="bg-blue-50 border border-blue-200 rounded p-2">
                <div className="flex items-center gap-1.5 mb-0.5">
                    <MessageSquare className="h-3 w-3 text-blue-600" />
                    <span className="text-xs font-semibold text-blue-900">You</span>
                    <span className="text-xs text-blue-600 ml-auto">
                        Turn {idx + 1}
                    </span>
                </div>
                <p className="text-xs text-slate-700">{message.userMessage}</p>
            </div>

            {/* Responses Side by Side */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-2">
                {/* Direct API Response */}
                <Card className="border-red-200 bg-red-50/30">
                    <CardHeader className="pb-1 pt-2 px-2 bg-red-100/50">
                        <CardTitle className="flex items-center gap-1.5 text-red-700 text-xs">
                            <XCircle className="h-3 w-3" />
                            Direct API
                            <span className="ml-auto text-xs font-normal bg-red-200 px-1.5 py-0.5 rounded">
                                {message.directContextLength !== undefined ? `${message.directContextLength} msgs` : 'Last 15 Context'}
                            </span>
                            {message.directContextLength !== undefined && (
                                <span className="text-xs text-red-600 ml-1">
                                    ({message.directContextLength} context)
                                </span>
                            )}
                            <button
                                onClick={() => setShowDirectApi(!showDirectApi)}
                                className={`ml-1 ${message.directApiResponse ? 'text-red-600 hover:text-red-800' : 'text-slate-400'} ${showDirectApi ? 'bg-red-200 rounded' : ''}`}
                                title={message.directApiResponse ? "Toggle API Response" : "No API response available"}
                            >
                                <Code className="h-3 w-3" />
                            </button>
                        </CardTitle>
                    </CardHeader>
                    <CardContent className="pt-2 px-2 pb-2">
                        {message.directResponse ? (
                            <>
                                <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap">
                                    {message.directResponse}
                                </p>
                                {showDirectApi && (
                                    <div className="mt-2 p-2 bg-slate-900 rounded text-xs text-slate-300 overflow-auto max-h-60 border border-slate-700">
                                        <div className="flex items-center justify-between mb-1 pb-1 border-b border-slate-700">
                                            <span className="text-slate-400 text-xs font-semibold">Raw API Response</span>
                                            <button
                                                onClick={() => setShowDirectApi(false)}
                                                className="text-slate-500 hover:text-slate-300 text-xs"
                                            >
                                                Hide
                                            </button>
                                        </div>
                                        <pre className="whitespace-pre-wrap text-xs">
                                            {message.directApiResponse 
                                                ? JSON.stringify(message.directApiResponse, null, 2)
                                                : "No API response data available"}
                                        </pre>
                                    </div>
                                )}
                            </>
                        ) : (
                            <div className="flex items-center justify-center py-2">
                                <Loader2 className="h-3 w-3 animate-spin text-red-600" />
                            </div>
                        )}
                    </CardContent>
                </Card>

                {/* Proxy Response */}
                <Card className="border-green-200 bg-green-50/30">
                    <CardHeader className="pb-1 pt-2 px-2 bg-green-100/50">
                        <CardTitle className="flex items-center gap-1.5 text-green-700 text-xs">
                            <CheckCircle2 className="h-3 w-3" />
                            Thinker-Curator Proxy
                            <span className="ml-auto text-xs font-normal bg-green-200 px-1.5 py-0.5 rounded">
                                {message.proxyMemories > 0 ? `${message.proxyMemories} memories` : 'With Context'}
                            </span>
                            {message.proxyContextLength !== undefined && (
                                <span className="text-xs text-green-600 ml-1">
                                    ({message.proxyContextLength} chars)
                                </span>
                            )}
                            <button
                                onClick={() => setShowProxyApi(!showProxyApi)}
                                className={`ml-1 ${message.proxyApiResponse ? 'text-green-600 hover:text-green-800' : 'text-slate-400'} ${showProxyApi ? 'bg-green-200 rounded' : ''}`}
                                title={message.proxyApiResponse ? "Toggle API Response" : "No API response available"}
                            >
                                <Code className="h-3 w-3" />
                            </button>
                        </CardTitle>
                    </CardHeader>
                    <CardContent className="pt-2 px-2 pb-2">
                        {message.proxyResponse ? (
                            <>
                                <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap">
                                    {message.proxyResponse}
                                </p>
                                {/* Storage Decision and Scores */}
                                {message.storageDecision && (
                                    <div className="mt-2 p-1.5 bg-slate-100 rounded border border-slate-300">
                                        <div className="flex items-center gap-2 text-xs">
                                            <span className="font-semibold text-slate-700">Storage:</span>
                                            <span className={`px-1.5 py-0.5 rounded text-xs font-medium ${
                                                message.storageDecision === 'STORE' ? 'bg-green-200 text-green-800' :
                                                message.storageDecision === 'SUMMARIZE' ? 'bg-yellow-200 text-yellow-800' :
                                                'bg-red-200 text-red-800'
                                            }`}>
                                                {message.storageDecision}
                                            </span>
                                            {message.storageScores && (
                                                <span className="text-slate-600 text-xs ml-auto">
                                                Thinker: {message.storageScores.thinker.toFixed(2)} | 
                                                Curator: {message.storageScores.curator.toFixed(2)} | 
                                                Final: {message.storageScores.final.toFixed(2)}
                                            </span>
                                            )}
                                        </div>
                                    </div>
                                )}
                                {showProxyApi && (
                                    <div className="mt-2 p-2 bg-slate-900 rounded text-xs text-slate-300 overflow-auto max-h-60 border border-slate-700">
                                        <div className="flex items-center justify-between mb-1 pb-1 border-b border-slate-700">
                                            <span className="text-slate-400 text-xs font-semibold">Raw API Response</span>
                                            <button
                                                onClick={() => setShowProxyApi(false)}
                                                className="text-slate-500 hover:text-slate-300 text-xs"
                                            >
                                                Hide
                                            </button>
                                        </div>
                                        <pre className="whitespace-pre-wrap text-xs">
                                            {message.proxyApiResponse 
                                                ? JSON.stringify(message.proxyApiResponse, null, 2)
                                                : "No API response data available"}
                                        </pre>
                                    </div>
                                )}
                            </>
                        ) : (
                            <div className="flex items-center justify-center py-2">
                                <Loader2 className="h-3 w-3 animate-spin text-green-600" />
                            </div>
                        )}
                    </CardContent>
                </Card>
            </div>
        </div>
    );
};

const ConversationComparison: React.FC = () => {
    const [conversationId, setConversationId] = useState(`conv_${Date.now()}`);
    const [input, setInput] = useState('');
    const [loading, setLoading] = useState(false);
    const [messages, setMessages] = useState<Message[]>([]);
    const [autoStore, setAutoStore] = useState(true);
    const [llmProvider, setLlmProvider] = useState('mistral');
    const [llmModel, setLlmModel] = useState('mistral-small-latest');
    const [availableModels, setAvailableModels] = useState<AvailableModels | null>(null);
    const messagesEndRef = useRef<HTMLDivElement>(null);
    
    // Cumulative token tracking
    const [cumulativeTokens, setCumulativeTokens] = useState({
        direct: { input: 0, output: 0, total: 0 },
        proxy: { input: 0, output: 0, total: 0 }
    });
    
    // Conversation aliases for context selection (multi-select)
    const [conversationAliases, setConversationAliases] = useState<Array<{conversation_id: string, alias: string, description?: string}>>([]);
    const [selectedContextConversationIds, setSelectedContextConversationIds] = useState<string[]>([]);
    const [isContextDropdownOpen, setIsContextDropdownOpen] = useState(false);
    const contextDropdownRef = useRef<HTMLDivElement>(null);

    // Fetch available models and conversation aliases on mount
    useEffect(() => {
        api.get<AvailableModels>('/llm-proxy/models')
            .then(response => {
                setAvailableModels(response.data);
                // Set default model for selected provider
                if (response.data.models[llmProvider] && response.data.models[llmProvider].length > 0) {
                    setLlmModel(response.data.models[llmProvider][0].value);
                }
            })
            .catch(error => {
                console.error('Failed to fetch available models:', error);
            });
        
        // Fetch conversation aliases
        api.get<{conversations: Array<{conversation_id: string, alias: string, description?: string}>, total: number}>('/conversations/list')
            .then(response => {
                setConversationAliases(response.data.conversations);
                // Default: Select all conversations (including current)
                const allIds = [conversationId, ...response.data.conversations.map(c => c.conversation_id)];
                if (allIds.length > 0) {
                    setSelectedContextConversationIds(allIds);
                }
            })
            .catch(error => {
                console.error('Failed to fetch conversation aliases:', error);
                // Even on error, at least select current conversation
                setSelectedContextConversationIds([conversationId]);
            });
    }, []);

    // Update selected conversations when conversationId changes (only if nothing selected yet)
    useEffect(() => {
        if (selectedContextConversationIds.length === 0) {
            const allIds = [conversationId, ...conversationAliases.map(c => c.conversation_id)];
            if (allIds.length > 0) {
                setSelectedContextConversationIds(allIds);
            }
        }
    }, [conversationId]);

    // Close dropdown when clicking outside
    useEffect(() => {
        const handleClickOutside = (event: MouseEvent) => {
            if (contextDropdownRef.current && !contextDropdownRef.current.contains(event.target as Node)) {
                setIsContextDropdownOpen(false);
            }
        };
        document.addEventListener('mousedown', handleClickOutside);
        return () => document.removeEventListener('mousedown', handleClickOutside);
    }, []);

    // Update model when provider changes
    useEffect(() => {
        if (availableModels && availableModels.models[llmProvider] && availableModels.models[llmProvider].length > 0) {
            setLlmModel(availableModels.models[llmProvider][0].value);
        }
    }, [llmProvider, availableModels]);

    // Auto-scroll to bottom when new messages arrive
    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages]);

    const handleSendMessage = async () => {
        if (!input.trim() || loading) return;

        const userMessage = input.trim();
        setInput('');
        setLoading(true);

        // Add user message immediately
        const messageId = `msg_${Date.now()}`;
        const newMessage: Message = {
            id: messageId,
            userMessage,
            directResponse: '',
            proxyResponse: '',
            proxyMemories: 0,
            timestamp: new Date()
        };

        setMessages(prev => [...prev, newMessage]);

        try {
            // Make REAL direct API call with last 15 messages as context
            let directResponse = "";
            let directApiResponseData: any = null;
            try {
                // Get last 15 messages for context
                const recentMessages = messages.slice(-15).map(msg => ({
                    role: 'user' as const,
                    content: msg.userMessage
                }));
                
                const directApiResponse = await api.post<{llm_response: string, api_response?: any, context_used?: string, message?: string}>('/llm-proxy/direct', {
                    user_message: userMessage,
                    llm_provider: llmProvider,
                    llm_model: llmModel,
                    conversation_history: recentMessages
                });
                directResponse = directApiResponse.data.llm_response;
                directApiResponseData = {
                    ...directApiResponse.data,
                    context_used: directApiResponse.data.context_used,
                    message: directApiResponse.data.message,
                    api_response: directApiResponse.data.api_response  // Ensure api_response is included
                };
            } catch (error: any) {
                // Fallback if direct API fails
                directResponse = messages.length === 0 
                    ? "I'd be happy to help! Could you provide more details about what you'd like to discuss?"
                    : "I don't have access to our previous conversation history. Each message I receive is independent, so I can't remember what we discussed earlier. Could you provide more context about what you're referring to?";
                directApiResponseData = error.response?.data || { error: error.message };
            }

            // Call proxy with conversation context - uses selected provider/model
            // Use selected context conversation IDs if set, otherwise use current conversation
            const contextConversationIds = selectedContextConversationIds.length > 0 
                ? selectedContextConversationIds 
                : [conversationId];
            
            // Optimized: Reduced top_k to 3 for efficiency, but keep min_relevance_score at 0.3 for better recall
            // Lower threshold ensures personal queries like "which course" can find relevant memories
            // Use chat-and-store endpoint when autoStore is enabled to store both user messages and AI responses
            const endpoint = autoStore ? '/llm-proxy/chat-and-store' : '/llm-proxy/chat';
            const proxyResponse = await api.post<LLMProxyResponse>(endpoint, {
                user_message: userMessage,
                conversation_id: conversationId,  // Current conversation for storing
                context_conversation_ids: contextConversationIds,  // Multiple context conversations for retrieval
                top_k_memories: 3,  // Reduced from 5 to 3 (Mem0-style optimization)
                min_relevance_score: 0.3,  // Keep at 0.3 for better recall of personal information
                include_salience_analysis: true,
                llm_provider: llmProvider,
                llm_model: llmModel
            });
            
            // Auto-summarize and name conversation after 3 messages
            if (messages.length === 2 && autoStore) {  // After 3rd message (0-indexed, so length 2 = 3rd)
                try {
                    await api.post('/conversations/auto-summarize-and-name', {
                        conversation_id: conversationId
                    });
                    // Refresh aliases to get the new name
                    const aliasResponse = await api.get<{conversations: Array<{conversation_id: string, alias: string, description?: string}>, total: number}>('/conversations/list');
                    setConversationAliases(aliasResponse.data.conversations);
                } catch (error) {
                    console.error('Failed to auto-summarize conversation:', error);
                }
            }

            // Extract token usage from API responses
            const extractTokens = (apiResponse: any) => {
                if (!apiResponse) return { input: 0, output: 0, total: 0 };
                
                // Handle nested structure: api_response.response.usage (for direct API)
                // or direct response.usage (for proxy API response)
                
                // First, try to get the actual response data
                let responseData: any = null;
                
                // Check if it's the nested structure from direct API (api_response.response)
                if (apiResponse.api_response) {
                    responseData = apiResponse.api_response.response || apiResponse.api_response;
                } else if (apiResponse.response) {
                    responseData = apiResponse.response;
                } else {
                    responseData = apiResponse;
                }
                
                if (!responseData) return { input: 0, output: 0, total: 0 };
                
                // Gemini format - check usageMetadata first (most common for Gemini)
                if (responseData.usageMetadata) {
                    const usage = responseData.usageMetadata;
                    return {
                        input: usage.promptTokenCount || 0,
                        output: usage.candidatesTokenCount || 0,
                        total: usage.totalTokenCount || (usage.promptTokenCount || 0) + (usage.candidatesTokenCount || 0)
                    };
                }
                
                // OpenRouter/Groq format (OpenAI-compatible)
                if (responseData.usage) {
                    return {
                        input: responseData.usage.prompt_tokens || 0,
                        output: responseData.usage.completion_tokens || 0,
                        total: responseData.usage.total_tokens || 0
                    };
                }
                
                // Ollama format
                if (responseData.prompt_eval_count !== undefined) {
                    return {
                        input: responseData.prompt_eval_count || 0,
                        output: responseData.eval_count || 0,
                        total: (responseData.prompt_eval_count || 0) + (responseData.eval_count || 0)
                    };
                }
                
                // Try checking the root level for Gemini (sometimes usageMetadata is at root)
                if (apiResponse.usageMetadata) {
                    const usage = apiResponse.usageMetadata;
                    return {
                        input: usage.promptTokenCount || 0,
                        output: usage.candidatesTokenCount || 0,
                        total: usage.totalTokenCount || (usage.promptTokenCount || 0) + (usage.candidatesTokenCount || 0)
                    };
                }
                
                // Fallback: estimate from context_length if available
                if (apiResponse.context_length) {
                    return {
                        input: apiResponse.context_length || 0,
                        output: 0, // Unknown
                        total: apiResponse.context_length || 0
                    };
                }
                
                // Last resort: log for debugging
                console.warn("Could not extract token usage from API response:", apiResponse);
                return { input: 0, output: 0, total: 0 };
            };
            
            // Extract tokens - directApiResponseData already has api_response nested
            const directTokens = extractTokens(directApiResponseData);
            const proxyTokens = extractTokens(proxyResponse.data.api_response);
            
            // Debug logging (remove in production)
            if (directTokens.total === 0 && directApiResponseData) {
                console.log("Direct API token extraction failed. Response structure:", {
                    hasApiResponse: !!directApiResponseData.api_response,
                    apiResponseKeys: directApiResponseData.api_response ? Object.keys(directApiResponseData.api_response) : [],
                    responseKeys: directApiResponseData.api_response?.response ? Object.keys(directApiResponseData.api_response.response) : []
                });
            }
            
            // Update cumulative tokens
            setCumulativeTokens(prev => ({
                direct: {
                    input: prev.direct.input + directTokens.input,
                    output: prev.direct.output + directTokens.output,
                    total: prev.direct.total + directTokens.total
                },
                proxy: {
                    input: prev.proxy.input + proxyTokens.input,
                    output: prev.proxy.output + proxyTokens.output,
                    total: prev.proxy.total + proxyTokens.total
                }
            }));

            // Update message with responses and detailed metrics
            setMessages(prev => prev.map(msg => 
                msg.id === messageId 
                    ? {
                        ...msg,
                        directResponse,
                        proxyResponse: proxyResponse.data.llm_response,
                        proxyMemories: proxyResponse.data.memory_count,
                        directApiResponse: directApiResponseData,
                        proxyApiResponse: proxyResponse.data,
                        directContextLength: directApiResponseData?.context_used ? 
                            (typeof directApiResponseData.context_used === 'string' && directApiResponseData.context_used.includes('last_') ?
                                parseInt(directApiResponseData.context_used.split('_')[1]) : 0) : 0,
                        proxyContextLength: proxyResponse.data.context_length,
                        directContextUsed: directApiResponseData?.context_used || 'none',
                        proxyEnrichedContext: proxyResponse.data.enriched_context,
                        retrievedMemories: (proxyResponse.data.retrieved_memories || []).map((mem: any) => ({
                            text: mem.text || mem.memory?.text || '',
                            relevance_score: mem.relevance_score || 0
                        })),
                        contextExpansionRatio: proxyResponse.data.direct_api_comparison?.context_expansion_ratio || 1.0,
                        additionalTokens: proxyResponse.data.direct_api_comparison?.additional_tokens || 0,
                        salienceAnalysis: proxyResponse.data.salience_analysis
                    }
                    : msg
            ));

            // Note: When autoStore is enabled, chat-and-store endpoint already handles storage
            // of both user messages and AI responses. Update UI with storage decision from salience_analysis.
            if (proxyResponse.data.salience_analysis) {
                // Update message with storage decision and scores from salience analysis
                setMessages(prev => prev.map(msg => 
                    msg.id === messageId 
                        ? {
                            ...msg,
                            storageDecision: proxyResponse.data.salience_analysis?.decision || 'STORE',
                            storageScores: {
                                thinker: proxyResponse.data.salience_analysis!.thinker_score,
                                curator: proxyResponse.data.salience_analysis!.curator_score,
                                final: proxyResponse.data.salience_analysis!.final_score
                            }
                        }
                        : msg
                ));
            }

        } catch (error: any) {
            console.error('Failed to get responses:', error);
            setMessages(prev => prev.map(msg => 
                msg.id === messageId 
                    ? {
                        ...msg,
                        directResponse: "Error: Direct API call failed",
                        proxyResponse: `Error: ${error.response?.data?.detail || error.message}`
                    }
                    : msg
            ));
        } finally {
            setLoading(false);
        }
    };

    const handleKeyPress = (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSendMessage();
        }
    };

    const handleNewConversation = async () => {
        const newConvId = `conv_${Date.now()}`;
        setConversationId(newConvId);
        setMessages([]);
        setInput('');
        setSelectedContextConversationIds([]);  // Reset context selection
        setCumulativeTokens({
            direct: { input: 0, output: 0, total: 0 },
            proxy: { input: 0, output: 0, total: 0 }
        });
        
        // Refresh conversation aliases to include new conversation
        try {
            const response = await api.get<{conversations: Array<{conversation_id: string, alias: string, description?: string}>, total: number}>('/conversations/list');
            setConversationAliases(response.data.conversations);
        } catch (error) {
            console.error('Failed to fetch conversation aliases:', error);
        }
    };

    const handleClearMessages = () => {
        if (confirm('Clear all messages? This will reset the conversation.')) {
            setMessages([]);
            setCumulativeTokens({
                direct: { input: 0, output: 0, total: 0 },
                proxy: { input: 0, output: 0, total: 0 }
            });
        }
    };

    const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);
    
    // Auto-select latest message when new message is added and has responses
    useEffect(() => {
        if (messages.length > 0) {
            const latestMessage = messages[messages.length - 1];
            // Select when both responses are available
            if (latestMessage.directResponse && latestMessage.proxyResponse) {
                setSelectedMessageId(latestMessage.id);
            }
        }
    }, [messages]);
    
    const selectedMessage = messages.find(m => m.id === selectedMessageId) || (messages.length > 0 ? messages[messages.length - 1] : null);

    return (
        <div className="flex flex-col h-[calc(100vh-4rem)] max-w-[95vw] mx-auto p-3">
            {/* Header */}
            <div className="mb-3 flex-shrink-0">
                <div className="flex items-center justify-between mb-1">
                    <div>
                        <h1 className="text-xl font-bold text-slate-900">Multi-Turn Conversation Comparison</h1>
                        <p className="text-xs text-slate-600 mt-0.5">
                            Compare direct API vs proxy across multiple conversation turns
                        </p>
                    </div>
                    <div className="flex gap-2">
                        <Button
                            variant="outline"
                            size="sm"
                            onClick={handleNewConversation}
                            className="text-xs"
                        >
                            <RefreshCw className="h-3 w-3 mr-1" />
                            New Conversation
                        </Button>
                        {messages.length > 0 && (
                            <Button
                                variant="outline"
                                size="sm"
                                onClick={handleClearMessages}
                                className="text-xs text-red-600"
                            >
                                <Trash2 className="h-3 w-3 mr-1" />
                                Clear
                            </Button>
                        )}
                    </div>
                </div>

                {/* Modern Compact Configuration Row */}
                <div className="bg-gradient-to-r from-slate-50 to-white border border-slate-200 rounded-lg p-3 mt-3 shadow-sm">
                    <div className="flex items-center gap-3 flex-wrap">
                        {/* Conversation ID */}
                        <div className="flex-1 min-w-[140px]">
                            <label className="text-xs font-semibold text-slate-600 mb-1 block">
                                Conversation ID
                            </label>
                            <Input
                                type="text"
                                className="text-sm h-8 px-3 border-slate-300 focus:border-blue-500 focus:ring-2 focus:ring-blue-200 transition-all"
                                value={conversationId}
                                onChange={(e) => setConversationId(e.target.value)}
                                placeholder="conv_..."
                            />
                        </div>
                        
                        {/* Context Conversations - Modern Multi-Select */}
                        <div className="flex-1 min-w-[220px]" ref={contextDropdownRef}>
                            <label className="text-xs font-semibold text-slate-600 mb-1 block">
                                Context Conversations
                            </label>
                            <div className="relative">
                                <button
                                    type="button"
                                    onClick={() => setIsContextDropdownOpen(!isContextDropdownOpen)}
                                    className="w-full px-3 py-1.5 text-sm border border-slate-300 rounded-lg bg-white hover:border-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 shadow-sm transition-all flex items-center justify-between h-8"
                                >
                                    <span className="text-slate-700">
                                        {(() => {
                                            const allConversationIds = [conversationId, ...conversationAliases.map(c => c.conversation_id)];
                                            const allSelected = allConversationIds.length > 0 && 
                                                allConversationIds.every(id => selectedContextConversationIds.includes(id));
                                            return allSelected 
                                                ? 'All conversations'
                                                : `${selectedContextConversationIds.length} selected`;
                                        })()}
                                    </span>
                                    <ChevronDown className={`h-4 w-4 text-slate-500 transition-transform ${isContextDropdownOpen ? 'rotate-180' : ''}`} />
                                </button>
                                
                                {isContextDropdownOpen && (
                                    <div className="absolute z-50 w-full mt-1 bg-white border border-slate-200 rounded-lg shadow-lg max-h-64 overflow-y-auto">
                                        <div className="p-1">
                                            {/* All Conversations Option */}
                                            {(() => {
                                                const allConversationIds = [conversationId, ...conversationAliases.map(c => c.conversation_id)];
                                                const allSelected = allConversationIds.length > 0 && 
                                                    allConversationIds.every(id => selectedContextConversationIds.includes(id));
                                                return (
                                                    <label className="flex items-center gap-2 px-3 py-2 hover:bg-slate-50 rounded cursor-pointer group">
                                                        <input
                                                            type="checkbox"
                                                            checked={allSelected}
                                                            onChange={(e) => {
                                                                if (e.target.checked) {
                                                                    setSelectedContextConversationIds(allConversationIds);
                                                                } else {
                                                                    setSelectedContextConversationIds([]);
                                                                }
                                                            }}
                                                            className="w-4 h-4 rounded border-slate-300 text-blue-600 focus:ring-2 focus:ring-blue-500"
                                                        />
                                                        <span className="text-sm font-medium text-slate-700 flex-1">All conversations</span>
                                                        {allSelected && (
                                                            <Check className="h-4 w-4 text-blue-600" />
                                                        )}
                                                    </label>
                                                );
                                            })()}
                                            
                                            <div className="border-t border-slate-200 my-1"></div>
                                            
                                            {/* Current Conversation */}
                                            <label className="flex items-center gap-2 px-3 py-2 hover:bg-slate-50 rounded cursor-pointer">
                                                <input
                                                    type="checkbox"
                                                    checked={selectedContextConversationIds.includes(conversationId)}
                                                    onChange={(e) => {
                                                        if (e.target.checked) {
                                                            setSelectedContextConversationIds([...selectedContextConversationIds, conversationId]);
                                                        } else {
                                                            setSelectedContextConversationIds(selectedContextConversationIds.filter(id => id !== conversationId));
                                                        }
                                                    }}
                                                    className="w-4 h-4 rounded border-slate-300 text-blue-600 focus:ring-2 focus:ring-blue-500"
                                                />
                                                <div className="flex-1">
                                                    <span className="text-sm text-slate-700">Current</span>
                                                    <span className="text-xs text-slate-500 ml-2">({conversationId.slice(-8)})</span>
                                                </div>
                                                {selectedContextConversationIds.includes(conversationId) && (
                                                    <Check className="h-4 w-4 text-blue-600" />
                                                )}
                                            </label>
                                            
                                            {/* Other Conversations */}
                                            {conversationAliases.filter(c => c.conversation_id !== conversationId).map((conv) => (
                                                <label key={conv.conversation_id} className="flex items-center gap-2 px-3 py-2 hover:bg-slate-50 rounded cursor-pointer">
                                                    <input
                                                        type="checkbox"
                                                        checked={selectedContextConversationIds.includes(conv.conversation_id)}
                                                        onChange={(e) => {
                                                            if (e.target.checked) {
                                                                setSelectedContextConversationIds([...selectedContextConversationIds, conv.conversation_id]);
                                                            } else {
                                                                setSelectedContextConversationIds(selectedContextConversationIds.filter(id => id !== conv.conversation_id));
                                                            }
                                                        }}
                                                        className="w-4 h-4 rounded border-slate-300 text-blue-600 focus:ring-2 focus:ring-blue-500"
                                                    />
                                                    <div className="flex-1 min-w-0">
                                                        <span className="text-sm text-slate-700 truncate">{conv.alias}</span>
                                                        <span className="text-xs text-slate-500 ml-2">({conv.conversation_id.slice(-8)})</span>
                                                    </div>
                                                    {selectedContextConversationIds.includes(conv.conversation_id) && (
                                                        <Check className="h-4 w-4 text-blue-600 flex-shrink-0" />
                                                    )}
                                                </label>
                                            ))}
                                            
                                            {conversationAliases.length === 0 && (
                                                <div className="px-3 py-4 text-sm text-slate-500 text-center">
                                                    No other conversations found
                                                </div>
                                            )}
                                        </div>
                                    </div>
                                )}
                            </div>
                        </div>
                        
                        {/* LLM Provider */}
                        <div className="flex-1 min-w-[130px]">
                            <label className="text-xs font-semibold text-slate-600 mb-1 block">
                                Provider
                            </label>
                            <select
                                className="w-full px-3 py-1.5 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 shadow-sm transition-all h-8"
                                value={llmProvider}
                                onChange={(e) => setLlmProvider(e.target.value)}
                            >
                                <option value="mistral">Mistral</option>
                                <option value="gemini">Gemini</option>
                                <option value="groq">Groq</option>
                                <option value="openrouter">OpenRouter</option>
                                <option value="ollama">Ollama</option>
                            </select>
                        </div>
                        
                        {/* Model */}
                        <div className="flex-1 min-w-[180px]">
                            <label className="text-xs font-semibold text-slate-600 mb-1 block">
                                Model
                            </label>
                            <select
                                className="w-full px-3 py-1.5 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 shadow-sm transition-all h-8"
                                value={llmModel}
                                onChange={(e) => setLlmModel(e.target.value)}
                                disabled={!availableModels || !availableModels.models[llmProvider]}
                            >
                                {availableModels && availableModels.models[llmProvider] ? (
                                    availableModels.models[llmProvider].map((model) => (
                                        <option key={model.value} value={model.value}>
                                            {model.label}
                                        </option>
                                    ))
                                ) : (
                                    <option value={llmModel}>Loading...</option>
                                )}
                            </select>
                        </div>
                        
                        {/* Auto-store Checkbox */}
                        <div className="flex items-center gap-2 pt-6">
                            <input
                                type="checkbox"
                                id="autoStore"
                                checked={autoStore}
                                onChange={(e) => setAutoStore(e.target.checked)}
                                className="w-4 h-4 rounded border-slate-300 text-blue-600 focus:ring-2 focus:ring-blue-500"
                            />
                            <label htmlFor="autoStore" className="text-sm font-medium text-slate-700 whitespace-nowrap cursor-pointer">
                                Auto-store
                            </label>
                        </div>
                    </div>
                </div>
            </div>

            {/* Main Content Area - Split Layout */}
            <div className="flex-1 flex gap-3 min-h-0">
                {/* Left Side - Conversation */}
                <div className="flex-1 flex flex-col min-w-0">
                    {/* Messages Display */}
                    <div className="flex-1 overflow-y-auto mb-2 space-y-2 pr-1">
                    {messages.length === 0 ? (
                        <div className="h-full flex items-center justify-center text-center">
                            <div className="text-slate-400">
                                <MessageSquare className="h-8 w-8 mx-auto mb-2 opacity-30" />
                                <p className="text-xs">Start a conversation to see the comparison</p>
                                <p className="text-xs mt-1 text-slate-500">
                                    Type a message below and see how direct API vs proxy handle multi-turn conversations
                                </p>
                            </div>
                        </div>
                    ) : (
                        messages.map((message, idx) => (
                            <div 
                                key={message.id} 
                                onClick={() => setSelectedMessageId(message.id)}
                                className={`cursor-pointer ${selectedMessageId === message.id ? 'ring-2 ring-blue-500 rounded' : ''}`}
                            >
                                <MessageWithApiResponse message={message} idx={idx} />
                            </div>
                        ))
                    )}
                        <div ref={messagesEndRef} />
                    </div>

                    {/* Input Area */}
                    <Card className="border-t flex-shrink-0">
                        <CardContent className="pt-2 pb-2">
                            <div className="flex gap-1.5">
                                <Textarea
                                    placeholder="Type your message... (Press Enter to send, Shift+Enter for new line)"
                                    className="min-h-[50px] max-h-[80px] resize-none flex-1 text-xs py-1.5 px-2"
                                    value={input}
                                    onChange={(e) => setInput(e.target.value)}
                                    onKeyDown={handleKeyPress}
                                    disabled={loading}
                                />
                                <Button
                                    onClick={handleSendMessage}
                                    disabled={loading || !input.trim()}
                                    className="self-end h-[50px] w-[50px] p-0"
                                    size="sm"
                                >
                                    {loading ? (
                                        <Loader2 className="h-3 w-3 animate-spin" />
                                    ) : (
                                        <Send className="h-3 w-3" />
                                    )}
                                </Button>
                            </div>
                            <div className="mt-1 flex items-center justify-between text-xs text-slate-500">
                                <span>
                                    {messages.length} {messages.length === 1 ? 'message' : 'messages'} in conversation
                                </span>
                                <span>
                                    💡 Try follow-up questions to see how proxy maintains context!
                                </span>
                            </div>
                        </CardContent>
                    </Card>
                </div>

                {/* Metrics Panel - Right Side */}
                <div className="w-80 flex-shrink-0 border-l border-slate-200 pl-3 overflow-y-auto">
                    <div className="sticky top-0 bg-white pb-2 mb-2 border-b">
                        <h2 className="text-sm font-bold text-slate-900">Detailed Comparison Metrics</h2>
                        {selectedMessage && (
                            <p className="text-xs text-slate-500 mt-1">Turn {messages.findIndex(m => m.id === selectedMessage.id) + 1}</p>
                        )}
                    </div>
                    
                    {/* Cumulative Token Usage - At Top */}
                    <Card className="border-2 border-blue-200 bg-blue-50 mb-2">
                        <CardHeader className="pb-2 pt-2 px-2">
                            <CardTitle className="text-xs font-bold text-blue-900">Cumulative Token Usage</CardTitle>
                        </CardHeader>
                        <CardContent className="pt-2 px-2 pb-2 space-y-2">
                            <div className="text-xs space-y-1.5">
                                <div className="flex justify-between items-center border-b pb-1">
                                    <span className="text-red-600 font-semibold">Direct API:</span>
                                    <span className="font-bold">{cumulativeTokens.direct.total.toLocaleString()}</span>
                                </div>
                                <div className="pl-2 text-slate-600 space-y-0.5">
                                    <div className="flex justify-between text-xs">
                                        <span>Input:</span>
                                        <span>{cumulativeTokens.direct.input.toLocaleString()}</span>
                                    </div>
                                    <div className="flex justify-between text-xs">
                                        <span>Output:</span>
                                        <span>{cumulativeTokens.direct.output.toLocaleString()}</span>
                                    </div>
                                </div>
                                <div className="flex justify-between items-center border-t pt-1 mt-1">
                                    <span className="text-green-600 font-semibold">Proxy:</span>
                                    <span className="font-bold">{cumulativeTokens.proxy.total.toLocaleString()}</span>
                                </div>
                                <div className="pl-2 text-slate-600 space-y-0.5">
                                    <div className="flex justify-between text-xs">
                                        <span>Input:</span>
                                        <span>{cumulativeTokens.proxy.input.toLocaleString()}</span>
                                    </div>
                                    <div className="flex justify-between text-xs">
                                        <span>Output:</span>
                                        <span>{cumulativeTokens.proxy.output.toLocaleString()}</span>
                                    </div>
                                </div>
                                {cumulativeTokens.direct.total > 0 && cumulativeTokens.proxy.total > 0 && (
                                    <div className="pt-1 border-t mt-1">
                                        <div className="flex justify-between text-xs font-semibold">
                                            <span className="text-slate-700">Difference:</span>
                                            <span className={cumulativeTokens.proxy.total > cumulativeTokens.direct.total ? 'text-orange-600' : 'text-green-600'}>
                                                {cumulativeTokens.proxy.total > cumulativeTokens.direct.total ? '+' : ''}
                                                {(cumulativeTokens.proxy.total - cumulativeTokens.direct.total).toLocaleString()}
                                            </span>
                                        </div>
                                    </div>
                                )}
                            </div>
                        </CardContent>
                    </Card>
                    
                    {selectedMessage ? (
                        <MetricsPanel message={selectedMessage} />
                    ) : (
                        <div className="text-xs text-slate-400 p-4 text-center">
                            Select a message to view detailed metrics
                        </div>
                    )}
                </div>
            </div>

        </div>
    );
};

export default ConversationComparison;

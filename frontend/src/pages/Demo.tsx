import React, { useState } from 'react';
import { Button } from '../components/ui/Button';
import { Textarea } from '../components/ui/Input';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';
import ScoreCard from '../components/shared/ScoreCard';
import { api } from '../services/api';
import { 
    type NegotiationResponse, 
    NegotiationStrategy, 
    DecisionType,
    type ProactiveRetrievalResponse,
    type RetrievedMemory,
    type MemoryStoreResponse
} from '../services/types';
import { Loader2, Save, Trash2, FileText, Brain, CheckCircle2, XCircle, Search, Sparkles, AlertCircle } from 'lucide-react';

const Demo: React.FC = () => {
    const [input, setInput] = useState('');
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState<NegotiationResponse | null>(null);
    const [storing, setStoring] = useState(false);
    const [storageStatus, setStorageStatus] = useState<'idle' | 'storing' | 'success' | 'error' | 'duplicate'>('idle');
    const [storageError, setStorageError] = useState<string | null>(null);
    const [retrievedMemories, setRetrievedMemories] = useState<RetrievedMemory[]>([]);
    const [retrieving, setRetrieving] = useState(false);
    const [deletingMemoryId, setDeletingMemoryId] = useState<string | null>(null);

    const handleStoreMemory = async (text: string, decision: DecisionType) => {
        setStoring(true);
        setStorageStatus('storing');
        setStorageError(null);

        try {
            const response = await api.post<MemoryStoreResponse>('/memory/store', {
                conversation_id: 'demo-session',
                turn_id: Date.now().toString(),
                text: text,
                metadata: { 
                    source: 'demo',
                    decision: decision,
                    auto_stored: true
                }
            });
            
            if (response.data.is_duplicate) {
                setStorageStatus('duplicate');
                setStorageError(response.data.message || 'This memory already exists');
                // Clear duplicate message after 3 seconds
                setTimeout(() => {
                    setStorageStatus('idle');
                    setStorageError(null);
                }, 3000);
            } else {
                setStorageStatus('success');
                // Refresh retrieved memories to show the new one
                if (result) {
                    handleProactiveRetrieval(input);
                }
                // Clear success message after 3 seconds
                setTimeout(() => setStorageStatus('idle'), 3000);
            }
        } catch (error: any) {
            console.error('Failed to store memory:', error);
            setStorageStatus('error');
            setStorageError(error.response?.data?.detail || 'Failed to store memory');
            // Clear error message after 5 seconds
            setTimeout(() => {
                setStorageStatus('idle');
                setStorageError(null);
            }, 5000);
        } finally {
            setStoring(false);
        }
    };

    const handleDeleteMemory = async (memoryId: string) => {
        if (!confirm('Are you sure you want to delete this memory?')) {
            return;
        }

        setDeletingMemoryId(memoryId);
        try {
            await api.delete(`/memory/${memoryId}`);
            // Remove from retrieved memories
            setRetrievedMemories(prev => prev.filter(m => m.memory.memory_id !== memoryId));
            // Refresh retrieval if we have a result
            if (result) {
                handleProactiveRetrieval(input);
            }
        } catch (error: any) {
            console.error('Failed to delete memory:', error);
            alert('Failed to delete memory: ' + (error.response?.data?.detail || error.message));
        } finally {
            setDeletingMemoryId(null);
        }
    };

    const handleProactiveRetrieval = async (context: string) => {
        setRetrieving(true);
        try {
            const response = await api.post<ProactiveRetrievalResponse>('/proactive/retrieve', {
                context: context,
                top_k: 5,
                min_score: 0.5
            });
            console.log('Proactive retrieval response:', response.data);
            setRetrievedMemories(response.data.memories || []);
        } catch (error: any) {
            console.error('Proactive retrieval failed:', error);
            console.error('Error details:', error.response?.data || error.message);
            // Don't show error to user - retrieval is optional
            setRetrievedMemories([]);
        } finally {
            setRetrieving(false);
        }
    };

    const handleNegotiate = async () => {
        if (!input.trim()) return;

        setLoading(true);
        setResult(null);
        setStorageStatus('idle');
        setStorageError(null);
        setRetrievedMemories([]); // Clear previous retrievals

        try {
            const response = await api.post<NegotiationResponse>('/agents/negotiate', {
                text: input,
                strategy: NegotiationStrategy.WEIGHTED,
                weights: { thinker: 0.5, curator: 0.5 } // Default weights
            });
            setResult(response.data);
            
            // Proactively retrieve relevant memories after negotiation
            handleProactiveRetrieval(input);
            
            // Automatically store if decision is STORE
            if (response.data.decision === DecisionType.STORE) {
                // Small delay to show the decision first, then auto-store
                setTimeout(() => {
                    handleStoreMemory(input, response.data.decision);
                }, 500);
            }
        } catch (error) {
            console.error('Negotiation failed:', error);
            setStorageStatus('error');
            setStorageError('Failed to negotiate decision');
        } finally {
            setLoading(false);
        }
    };

    // Manual store handler (for other decisions or retry)
    const handleManualStore = async () => {
        if (!result || !input) return;
        await handleStoreMemory(input, result.decision);
    };

    const getDecisionColor = (decision: DecisionType) => {
        switch (decision) {
            case DecisionType.STORE: return 'text-green-600 bg-green-50 border-green-200';
            case DecisionType.DISCARD: return 'text-red-600 bg-red-50 border-red-200';
            case DecisionType.SUMMARIZE: return 'text-amber-600 bg-amber-50 border-amber-200';
            default: return 'text-slate-600 bg-slate-50 border-slate-200';
        }
    };

    const getDecisionIcon = (decision: DecisionType) => {
        switch (decision) {
            case DecisionType.STORE: return <Save className="h-6 w-6" />;
            case DecisionType.DISCARD: return <Trash2 className="h-6 w-6" />;
            case DecisionType.SUMMARIZE: return <FileText className="h-6 w-6" />;
            default: return null;
        }
    };

    return (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 h-full">
            {/* Column 1: Input */}
            <div className="space-y-6">
                <Card className="h-full">
                    <CardHeader>
                        <CardTitle>Input</CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-4">
                        <Textarea
                            placeholder="Enter conversation text or a memory snippet..."
                            className="min-h-[300px] resize-none"
                            value={input}
                            onChange={(e) => setInput(e.target.value)}
                        />
                        <Button
                            className="w-full"
                            onClick={handleNegotiate}
                            disabled={loading || !input.trim()}
                        >
                            {loading ? (
                                <>
                                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                    Negotiating...
                                </>
                            ) : (
                                'Negotiate Decision'
                            )}
                        </Button>
                    </CardContent>
                </Card>
            </div>

            {/* Column 2: Response */}
            <div className="space-y-6">
                {result ? (
                    <div className="space-y-4 animate-in fade-in slide-in-from-bottom-4 duration-500">
                        <div className="grid grid-cols-2 gap-3">
                            <ScoreCard
                                agent="thinker"
                                score={result.thinker_score}
                                className="h-full"
                            />
                            <ScoreCard
                                agent="curator"
                                score={result.curator_score}
                                className="h-full"
                            />
                        </div>

                        <Card className={`border-2 ${getDecisionColor(result.decision)}`}>
                            <CardHeader className="pb-2">
                                <CardTitle className="flex items-center gap-2 text-sm">
                                    {getDecisionIcon(result.decision)}
                                    Final Decision: {result.decision.toUpperCase()}
                                </CardTitle>
                            </CardHeader>
                            <CardContent>
                                <div className="space-y-3">
                                    <div>
                                        <span className="text-xs font-medium text-muted-foreground">Final Score: </span>
                                        <span className="text-xl font-bold ml-2">{result.final_score.toFixed(2)}</span>
                                    </div>

                                    <div className="bg-white/50 p-3 rounded-md">
                                        <p className="font-medium mb-1 text-xs">Rationale:</p>
                                        <p className="text-xs">{result.rationale}</p>
                                    </div>
                                </div>
                            </CardContent>
                        </Card>

                        {/* LLM Response Section */}
                        {result.llm_response && (
                            <Card className="border-blue-200 bg-blue-50/50">
                                <CardHeader className="pb-2">
                                    <CardTitle className="flex items-center gap-2 text-blue-700 text-sm">
                                        <Brain className="h-4 w-4" />
                                        AI Response
                                    </CardTitle>
                                </CardHeader>
                                <CardContent>
                                    <p className="text-slate-700 leading-relaxed whitespace-pre-wrap text-sm">
                                        {result.llm_response}
                                    </p>
                                </CardContent>
                            </Card>
                        )}

                        {/* Auto-Storage Status */}
                        {result.decision === DecisionType.STORE && (
                            <Card className={`border-2 ${
                                storageStatus === 'success' 
                                    ? 'border-green-300 bg-green-50' 
                                    : storageStatus === 'error'
                                    ? 'border-red-300 bg-red-50'
                                    : storageStatus === 'duplicate'
                                    ? 'border-amber-300 bg-amber-50'
                                    : storageStatus === 'storing'
                                    ? 'border-blue-300 bg-blue-50'
                                    : 'border-green-200 bg-green-50/30'
                            }`}>
                                <CardContent className="pt-4">
                                    {storageStatus === 'storing' && (
                                        <div className="flex items-center gap-2 text-blue-700">
                                            <Loader2 className="h-4 w-4 animate-spin" />
                                            <span className="font-medium text-xs">Storing...</span>
                                        </div>
                                    )}
                                    {storageStatus === 'success' && (
                                        <div className="flex items-center gap-2 text-green-700">
                                            <CheckCircle2 className="h-4 w-4" />
                                            <span className="font-medium text-xs">Stored successfully!</span>
                                        </div>
                                    )}
                                    {storageStatus === 'duplicate' && (
                                        <div className="flex items-center gap-2 text-amber-700">
                                            <AlertCircle className="h-4 w-4" />
                                            <span className="font-medium text-xs">Already exists</span>
                                        </div>
                                    )}
                                    {storageStatus === 'error' && (
                                        <div className="space-y-2">
                                            <div className="flex items-center gap-2 text-red-700">
                                                <XCircle className="h-4 w-4" />
                                                <span className="font-medium text-xs">Failed to store</span>
                                            </div>
                                            {storageError && (
                                                <p className="text-xs text-red-600 ml-6">{storageError}</p>
                                            )}
                                            <Button
                                                variant="outline"
                                                size="sm"
                                                className="mt-2 ml-6 text-xs"
                                                onClick={handleManualStore}
                                                disabled={storing}
                                            >
                                                <Save className="mr-2 h-3 w-3" />
                                                Retry
                                            </Button>
                                        </div>
                                    )}
                                </CardContent>
                            </Card>
                        )}

                        {/* Manual Store Button */}
                        {result.decision !== DecisionType.STORE && (
                            <Button
                                variant="outline"
                                className="w-full text-xs"
                                onClick={handleManualStore}
                                disabled={storing}
                            >
                                {storing ? (
                                    <>
                                        <Loader2 className="mr-2 h-3 w-3 animate-spin" />
                                        Storing...
                                    </>
                                ) : (
                                    <>
                                        <Save className="mr-2 h-3 w-3" />
                                        Store Manually
                                    </>
                                )}
                            </Button>
                        )}

                        <div className="text-xs text-muted-foreground text-center">
                            Strategy: {result.strategy_used}
                        </div>
                    </div>
                ) : (
                    <div className="h-full flex items-center justify-center text-muted-foreground border-2 border-dashed rounded-lg p-8">
                        <div className="text-center space-y-2">
                            <Brain className="h-10 w-10 mx-auto opacity-20" />
                            <p className="text-sm">Enter text to see the negotiation process</p>
                        </div>
                    </div>
                )}
            </div>

            {/* Column 3: Relevant Memories */}
            <div className="space-y-6">
                <Card className="border-purple-200 bg-purple-50/50 h-full">
                    <CardHeader className="pb-2">
                        <CardTitle className="flex items-center gap-2 text-purple-700 text-sm">
                            {retrieving ? (
                                <Loader2 className="h-4 w-4 animate-spin" />
                            ) : (
                                <Sparkles className="h-4 w-4" />
                            )}
                            Related Memories
                            {retrievedMemories.length > 0 && (
                                <span className="ml-auto text-xs font-normal text-purple-600">
                                    {retrievedMemories.length}
                                </span>
                            )}
                        </CardTitle>
                    </CardHeader>
                    <CardContent>
                        {retrieving ? (
                            <div className="flex items-center justify-center py-8 text-purple-600">
                                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                <span className="text-xs">Searching...</span>
                            </div>
                        ) : retrievedMemories.length > 0 ? (
                            <div className="space-y-3 max-h-[calc(100vh-250px)] overflow-y-auto">
                                {retrievedMemories.map((item, idx) => (
                                    <div
                                        key={idx}
                                        className="bg-white/70 p-3 rounded-md border border-purple-200 hover:border-purple-300 transition-colors relative group"
                                    >
                                        <button
                                            onClick={() => handleDeleteMemory(item.memory.memory_id)}
                                            disabled={deletingMemoryId === item.memory.memory_id}
                                            className="absolute top-2 right-2 opacity-0 group-hover:opacity-100 transition-opacity p-1 hover:bg-red-100 rounded text-red-600 hover:text-red-700 disabled:opacity-50"
                                            title="Delete memory"
                                        >
                                            {deletingMemoryId === item.memory.memory_id ? (
                                                <Loader2 className="h-3 w-3 animate-spin" />
                                            ) : (
                                                <Trash2 className="h-3 w-3" />
                                            )}
                                        </button>
                                        
                                        <div className="flex items-start justify-between mb-2 pr-6">
                                            <div className="flex items-center gap-2">
                                                <Search className="h-3 w-3 text-purple-600" />
                                                <span className="text-xs font-semibold text-purple-700">
                                                    {(item.relevance_score * 100).toFixed(0)}%
                                                </span>
                                            </div>
                                            <div className="flex gap-2 text-xs">
                                                <span className="text-thinker-dark">
                                                    T: {item.thinker_relevance.toFixed(2)}
                                                </span>
                                                <span className="text-curator-dark">
                                                    C: {item.curator_relevance.toFixed(2)}
                                                </span>
                                            </div>
                                        </div>
                                        <p className="text-xs text-slate-700 mb-1 overflow-hidden" style={{
                                            display: '-webkit-box',
                                            WebkitLineClamp: 3,
                                            WebkitBoxOrient: 'vertical',
                                            maxHeight: '4.5em'
                                        }}>
                                            {item.memory.text}
                                        </p>
                                        <p className="text-xs text-slate-500 italic mt-1">
                                            {item.explanation}
                                        </p>
                                    </div>
                                ))}
                            </div>
                        ) : (
                            <div className="text-center py-8 text-slate-500">
                                <Search className="h-8 w-8 mx-auto mb-2 opacity-30" />
                                <p className="text-xs">No related memories found</p>
                                <p className="text-xs mt-1">Try storing some memories first</p>
                            </div>
                        )}
                    </CardContent>
                </Card>
            </div>
        </div>
    );
};

export default Demo;

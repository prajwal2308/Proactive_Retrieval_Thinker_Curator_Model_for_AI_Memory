import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { type MemoryDocument, type MemoryListResponse, DecisionType } from '../services/types';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import { Loader2, Search, ChevronLeft, ChevronRight, ChevronDown, ChevronUp, Trash2, Edit2, Save, X, MessageSquare } from 'lucide-react';
import { cn } from '../lib/utils';
import { format } from 'date-fns';

interface ConversationAlias {
    conversation_id: string;
    alias: string;
    description?: string;
    memory_count: number;
    created_at?: string;
}

const Memory: React.FC = () => {
    const [memories, setMemories] = useState<MemoryDocument[]>([]);
    const [conversations, setConversations] = useState<ConversationAlias[]>([]);
    const [loading, setLoading] = useState(true);
    const [page, setPage] = useState(1);
    const [totalPages, setTotalPages] = useState(1);
    const [expandedId, setExpandedId] = useState<string | null>(null);
    const [filterDecision, setFilterDecision] = useState<DecisionType | ''>('');
    const [selectedConversationId, setSelectedConversationId] = useState<string | null>(null);
    const [deletingMemoryId, setDeletingMemoryId] = useState<string | null>(null);
    const [editingAlias, setEditingAlias] = useState<string | null>(null);
    const [newAlias, setNewAlias] = useState('');
    const [newDescription, setNewDescription] = useState('');
    const [deletingConversationId, setDeletingConversationId] = useState<string | null>(null);

    const pageSize = 10;

    const fetchConversations = async () => {
        try {
            const response = await api.get<{ conversations: ConversationAlias[], total: number }>('/conversations/list');
            setConversations(response.data.conversations);
        } catch (error) {
            console.error('Failed to fetch conversations:', error);
        }
    };

    const fetchMemories = async () => {
        setLoading(true);
        try {
            const params: any = { page, page_size: pageSize };
            if (filterDecision) params.decision = filterDecision;
            if (selectedConversationId) params.conversation_id = selectedConversationId;

            const response = await api.get<MemoryListResponse>('/memory/all', { params });
            setMemories(response.data.memories);
            setTotalPages(Math.ceil(response.data.total / pageSize));
        } catch (error) {
            console.error('Failed to fetch memories:', error);
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        fetchConversations();
    }, []);

    useEffect(() => {
        fetchMemories();
    }, [page, filterDecision, selectedConversationId]);

    const toggleExpand = (id: string) => {
        setExpandedId(expandedId === id ? null : id);
    };

    const handleDeleteMemory = async (memoryId: string, e: React.MouseEvent) => {
        e.stopPropagation();
        
        if (!confirm('Are you sure you want to delete this memory?')) {
            return;
        }

        setDeletingMemoryId(memoryId);
        try {
            await api.delete(`/memory/${memoryId}`);
            await fetchMemories();
            await fetchConversations();
        } catch (error: any) {
            console.error('Failed to delete memory:', error);
            alert('Failed to delete memory: ' + (error.response?.data?.detail || error.message));
        } finally {
            setDeletingMemoryId(null);
        }
    };

    const handleSaveAlias = async (conversationId: string) => {
        try {
            await api.post('/conversations/alias', {
                conversation_id: conversationId,
                alias: newAlias,
                description: newDescription || undefined
            });
            setEditingAlias(null);
            setNewAlias('');
            setNewDescription('');
            await fetchConversations();
        } catch (error: any) {
            console.error('Failed to save alias:', error);
            alert('Failed to save alias: ' + (error.response?.data?.detail || error.message));
        }
    };

    const handleDeleteAlias = async (conversationId: string) => {
        if (!confirm('Delete alias for this conversation?')) return;
        try {
            await api.delete(`/conversations/alias/${conversationId}`);
            await fetchConversations();
        } catch (error: any) {
            console.error('Failed to delete alias:', error);
        }
    };

    const handleDeleteConversation = async (conversationId: string, e: React.MouseEvent) => {
        e.stopPropagation();
        
        const memoryCount = conversations.find(c => c.conversation_id === conversationId)?.memory_count || 0;
        const confirmMessage = `Are you sure you want to delete this conversation?\n\n` +
            `This will permanently delete:\n` +
            `- ${memoryCount} ${memoryCount === 1 ? 'memory' : 'memories'}\n` +
            `- The conversation alias (if any)\n\n` +
            `This action cannot be undone.`;
        
        if (!confirm(confirmMessage)) {
            return;
        }

        setDeletingConversationId(conversationId);
        try {
            const response = await api.delete(`/conversations/${conversationId}`);
            await fetchConversations();
            await fetchMemories();
            
            // If this was the selected conversation, clear selection
            if (selectedConversationId === conversationId) {
                setSelectedConversationId(null);
            }
            
            alert(`Conversation deleted successfully.\n${response.data.memories_deleted} memories deleted.`);
        } catch (error: any) {
            console.error('Failed to delete conversation:', error);
            alert('Failed to delete conversation: ' + (error.response?.data?.detail || error.message));
        } finally {
            setDeletingConversationId(null);
        }
    };

    const getMemoryId = (memory: MemoryDocument): string => {
        return memory.memory_id || memory._id || memory.id || 'unknown';
    };

    const getMemoryTimestamp = (memory: MemoryDocument): Date | null => {
        if (memory.timestamp) {
            return typeof memory.timestamp === 'string' ? new Date(memory.timestamp) : memory.timestamp as Date;
        }
        if (memory.created_at) {
            return new Date(memory.created_at);
        }
        return null;
    };

    const getDecisionBadge = (decision: DecisionType) => {
        const styles = {
            [DecisionType.STORE]: 'bg-green-100 text-green-800',
            [DecisionType.DISCARD]: 'bg-red-100 text-red-800',
            [DecisionType.SUMMARIZE]: 'bg-amber-100 text-amber-800',
        };
        return (
            <span className={cn("px-2 py-1 rounded-full text-xs font-medium", styles[decision])}>
                {decision.toUpperCase()}
            </span>
        );
    };

    const getConversationAlias = (conversationId: string): string => {
        const conv = conversations.find(c => c.conversation_id === conversationId);
        return conv?.alias || conversationId;
    };

    return (
        <div className="space-y-6">
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                <h1 className="text-3xl font-bold tracking-tight">Memory Store</h1>
                <div className="flex items-center gap-2">
                    <select
                        className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                        value={filterDecision}
                        onChange={(e) => {
                            setFilterDecision(e.target.value as DecisionType | '');
                            setPage(1);
                        }}
                    >
                        <option value="">All Decisions</option>
                        <option value={DecisionType.STORE}>Store</option>
                        <option value={DecisionType.SUMMARIZE}>Summarize</option>
                        <option value={DecisionType.DISCARD}>Discard</option>
                    </select>
                    <Button variant="outline" size="icon" onClick={fetchMemories}>
                        <Search className="h-4 w-4" />
                    </Button>
                </div>
            </div>

            {/* Conversations List */}
            <Card>
                <CardHeader>
                    <CardTitle className="flex items-center gap-2">
                        <MessageSquare className="h-5 w-5" />
                        Conversations ({conversations.length})
                    </CardTitle>
                </CardHeader>
                <CardContent>
                    <div className="space-y-2">
                        <div className="flex items-center gap-2 mb-2">
                            <Button
                                variant={selectedConversationId === null ? "default" : "outline"}
                                size="sm"
                                onClick={() => {
                                    setSelectedConversationId(null);
                                    setPage(1);
                                }}
                            >
                                All Conversations
                            </Button>
                        </div>
                        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2 max-h-60 overflow-y-auto">
                            {conversations.map((conv) => (
                                <div
                                    key={conv.conversation_id}
                                    className={cn(
                                        "p-3 border rounded-lg cursor-pointer transition-colors",
                                        selectedConversationId === conv.conversation_id
                                            ? "bg-blue-50 border-blue-300"
                                            : "hover:bg-muted/50"
                                    )}
                                    onClick={() => {
                                        setSelectedConversationId(conv.conversation_id);
                                        setPage(1);
                                    }}
                                >
                                    <div className="flex items-start justify-between">
                                        <div className="flex-1 min-w-0">
                                            <div className="font-semibold text-sm truncate">
                                                {editingAlias === conv.conversation_id ? (
                                                    <div className="space-y-1">
                                                        <Input
                                                            value={newAlias}
                                                            onChange={(e) => setNewAlias(e.target.value)}
                                                            placeholder="Alias name"
                                                            className="h-7 text-xs"
                                                            autoFocus
                                                        />
                                                        <Input
                                                            value={newDescription}
                                                            onChange={(e) => setNewDescription(e.target.value)}
                                                            placeholder="Description (optional)"
                                                            className="h-7 text-xs"
                                                        />
                                                        <div className="flex gap-1">
                                                            <Button
                                                                size="sm"
                                                                className="h-6 text-xs"
                                                                onClick={(e) => {
                                                                    e.stopPropagation();
                                                                    handleSaveAlias(conv.conversation_id);
                                                                }}
                                                            >
                                                                <Save className="h-3 w-3" />
                                                            </Button>
                                                            <Button
                                                                size="sm"
                                                                variant="outline"
                                                                className="h-6 text-xs"
                                                                onClick={(e) => {
                                                                    e.stopPropagation();
                                                                    setEditingAlias(null);
                                                                    setNewAlias('');
                                                                    setNewDescription('');
                                                                }}
                                                            >
                                                                <X className="h-3 w-3" />
                                                            </Button>
                                                        </div>
                                                    </div>
                                                ) : (
                                                    <span>{conv.alias}</span>
                                                )}
                                            </div>
                                            <div className="text-xs text-muted-foreground mt-1 truncate">
                                                {conv.conversation_id}
                                            </div>
                                            {conv.description && (
                                                <div className="text-xs text-muted-foreground mt-1">
                                                    {conv.description}
                                                </div>
                                            )}
                                            <div className="text-xs text-muted-foreground mt-1">
                                                {conv.memory_count} {conv.memory_count === 1 ? 'memory' : 'memories'}
                                            </div>
                                        </div>
                                        {editingAlias !== conv.conversation_id && (
                                            <div className="flex gap-1 ml-2" onClick={(e) => e.stopPropagation()}>
                                                <Button
                                                    variant="ghost"
                                                    size="icon"
                                                    className="h-6 w-6"
                                                    onClick={() => {
                                                        setEditingAlias(conv.conversation_id);
                                                        setNewAlias(conv.alias);
                                                        setNewDescription(conv.description || '');
                                                    }}
                                                    title="Edit alias"
                                                >
                                                    <Edit2 className="h-3 w-3" />
                                                </Button>
                                                {conv.alias !== conv.conversation_id && (
                                                    <Button
                                                        variant="ghost"
                                                        size="icon"
                                                        className="h-6 w-6 text-orange-600 hover:text-orange-700"
                                                        onClick={() => handleDeleteAlias(conv.conversation_id)}
                                                        title="Delete alias only"
                                                    >
                                                        <Trash2 className="h-3 w-3" />
                                                    </Button>
                                                )}
                                                <Button
                                                    variant="ghost"
                                                    size="icon"
                                                    className="h-6 w-6 text-red-600 hover:text-red-700 hover:bg-red-50"
                                                    onClick={(e) => handleDeleteConversation(conv.conversation_id, e)}
                                                    disabled={deletingConversationId === conv.conversation_id}
                                                    title="Delete entire conversation and all memories"
                                                >
                                                    {deletingConversationId === conv.conversation_id ? (
                                                        <Loader2 className="h-3 w-3 animate-spin" />
                                                    ) : (
                                                        <Trash2 className="h-3 w-3" />
                                                    )}
                                                </Button>
                                            </div>
                                        )}
                                    </div>
                                </div>
                            ))}
                        </div>
                        {conversations.length === 0 && (
                            <div className="text-center text-muted-foreground py-4">
                                No conversations found. Start a conversation to create memories.
                            </div>
                        )}
                    </div>
                </CardContent>
            </Card>

            {/* Memories List */}
            <Card>
                <CardHeader>
                    <CardTitle>
                        {selectedConversationId 
                            ? `Memories: ${getConversationAlias(selectedConversationId)}`
                            : 'All Memories'}
                    </CardTitle>
                </CardHeader>
                <CardContent className="p-0">
                    <div className="rounded-md border">
                        <div className="grid grid-cols-12 gap-4 p-4 font-medium border-b bg-muted/50 text-sm">
                            <div className="col-span-1">ID</div>
                            <div className="col-span-5 md:col-span-4">Content</div>
                            <div className="col-span-2 hidden md:block text-center">Scores</div>
                            <div className="col-span-3 md:col-span-2 text-center">Decision</div>
                            <div className="col-span-2 hidden md:block text-right">Time</div>
                            <div className="col-span-1 text-center">Actions</div>
                        </div>

                        {loading ? (
                            <div className="p-8 flex justify-center">
                                <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
                            </div>
                        ) : memories.length === 0 ? (
                            <div className="p-8 text-center text-muted-foreground">
                                {selectedConversationId 
                                    ? `No memories found for ${getConversationAlias(selectedConversationId)}.`
                                    : 'No memories found.'}
                            </div>
                        ) : (
                            memories.map((memory) => {
                                const memoryId = getMemoryId(memory);
                                const timestamp = getMemoryTimestamp(memory);
                                
                                return (
                                <div key={memoryId} className="border-b last:border-0">
                                    <div
                                        className="grid grid-cols-12 gap-4 p-4 items-center hover:bg-muted/50 transition-colors"
                                    >
                                        <div 
                                            className="col-span-1 text-xs font-mono truncate text-muted-foreground cursor-pointer"
                                            onClick={() => toggleExpand(memoryId)}
                                            title={memoryId}
                                        >
                                            {memoryId.length > 8 ? memoryId.slice(-8) : memoryId}
                                        </div>
                                        <div 
                                            className="col-span-5 md:col-span-4 text-sm truncate cursor-pointer"
                                            onClick={() => toggleExpand(memoryId)}
                                        >
                                            {memory.text}
                                        </div>
                                        <div 
                                            className="col-span-2 hidden md:block text-center text-xs cursor-pointer"
                                            onClick={() => toggleExpand(memoryId)}
                                        >
                                            <div className="flex justify-center gap-2">
                                                <span className="text-thinker-dark font-bold" title="Thinker">{memory.thinker_score.toFixed(2)}</span>
                                                <span className="text-gray-300">|</span>
                                                <span className="text-curator-dark font-bold" title="Curator">{memory.curator_score.toFixed(2)}</span>
                                            </div>
                                        </div>
                                        <div 
                                            className="col-span-3 md:col-span-2 text-center cursor-pointer"
                                            onClick={() => toggleExpand(memoryId)}
                                        >
                                            {getDecisionBadge(memory.decision)}
                                        </div>
                                        <div 
                                            className="col-span-2 hidden md:block text-right text-xs text-muted-foreground cursor-pointer"
                                            onClick={() => toggleExpand(memoryId)}
                                        >
                                            {timestamp ? format(timestamp, 'MMM d, HH:mm') : '-'}
                                        </div>
                                        <div className="col-span-1 flex justify-center">
                                            <Button
                                                variant="ghost"
                                                size="icon"
                                                className="h-8 w-8 text-red-600 hover:text-red-700 hover:bg-red-50"
                                                onClick={(e) => handleDeleteMemory(memoryId, e)}
                                                disabled={deletingMemoryId === memoryId}
                                                title="Delete memory"
                                            >
                                                {deletingMemoryId === memoryId ? (
                                                    <Loader2 className="h-4 w-4 animate-spin" />
                                                ) : (
                                                    <Trash2 className="h-4 w-4" />
                                                )}
                                            </Button>
                                        </div>

                                        {/* Mobile expand icon */}
                                        <div 
                                            className="col-span-1 md:hidden flex justify-end cursor-pointer"
                                            onClick={() => toggleExpand(memoryId)}
                                        >
                                            {expandedId === memoryId ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                                        </div>
                                    </div>

                                    {expandedId === memoryId && (
                                        <div className="p-4 bg-muted/30 text-sm space-y-4 animate-in slide-in-from-top-2 duration-200">
                                            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                                <div className="space-y-2">
                                                    <h4 className="font-medium text-muted-foreground">Full Text</h4>
                                                    <p className="p-3 bg-background rounded-md border">{memory.text}</p>
                                                </div>
                                                <div className="space-y-2">
                                                    <h4 className="font-medium text-muted-foreground">Rationale</h4>
                                                    <p className="p-3 bg-background rounded-md border">{memory.rationale}</p>
                                                </div>
                                            </div>

                                            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 pt-2">
                                                <div className="p-2 bg-background rounded border text-center">
                                                    <div className="text-xs text-muted-foreground">Thinker Score</div>
                                                    <div className="font-bold text-thinker-dark">{memory.thinker_score.toFixed(3)}</div>
                                                </div>
                                                <div className="p-2 bg-background rounded border text-center">
                                                    <div className="text-xs text-muted-foreground">Curator Score</div>
                                                    <div className="font-bold text-curator-dark">{memory.curator_score.toFixed(3)}</div>
                                                </div>
                                                <div className="p-2 bg-background rounded border text-center">
                                                    <div className="text-xs text-muted-foreground">Final Score</div>
                                                    <div className="font-bold">{memory.final_score.toFixed(3)}</div>
                                                </div>
                                                <div className="p-2 bg-background rounded border text-center">
                                                    <div className="text-xs text-muted-foreground">Conversation ID</div>
                                                    <div 
                                                        className="font-mono text-xs truncate cursor-pointer hover:text-blue-600"
                                                        onClick={() => {
                                                            setSelectedConversationId(memory.conversation_id);
                                                            setPage(1);
                                                        }}
                                                        title="Click to filter by this conversation"
                                                    >
                                                        {getConversationAlias(memory.conversation_id)}
                                                    </div>
                                                </div>
                                            </div>
                                        </div>
                                    )}
                                </div>
                                );
                            })
                        )}
                    </div>
                </CardContent>
            </Card>

            <div className="flex items-center justify-between">
                <div className="text-sm text-muted-foreground">
                    Page {page} of {totalPages || 1}
                </div>
                <div className="flex gap-2">
                    <Button
                        variant="outline"
                        size="sm"
                        onClick={() => setPage(p => Math.max(1, p - 1))}
                        disabled={page === 1 || loading}
                    >
                        <ChevronLeft className="h-4 w-4" /> Previous
                    </Button>
                    <Button
                        variant="outline"
                        size="sm"
                        onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                        disabled={page === totalPages || loading}
                    >
                        Next <ChevronRight className="h-4 w-4" />
                    </Button>
                </div>
            </div>
        </div>
    );
};

export default Memory;

import React from 'react';
import { Link } from 'react-router-dom';
import { Button } from '../components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '../components/ui/Card';
import { Brain, Database, GitMerge } from 'lucide-react';

const Home: React.FC = () => {
    return (
        <div className="space-y-12 w-full">
            {/* Hero Section */}
            <div className="text-center space-y-6 py-12 mx-auto">
                <h1 className="text-5xl font-bold bg-gradient-to-r from-thinker-600 to-curator-600 bg-clip-text text-transparent">
                    Thinker-Curator
                </h1>
                <h2 className="text-3xl font-semibold text-foreground">
                    Proactive Memory System
                </h2>
                <p className="text-xl text-muted-foreground max-w-3xl mx-auto">
                    An intelligent architecture that separates semantic importance (Thinker) from practical
                    relevance (Curator) to optimize long-term memory storage for LLMs.
                </p>
                <div className="flex gap-4 justify-center pt-4">
                    <Link to="/demo">
                        <Button size="lg" className="text-lg">
                            Get Started →
                        </Button>
                    </Link>
                </div>
            </div>

            {/* Features Grid */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <Card className="border-thinker-200 hover:shadow-lg transition-shadow">
                    <CardHeader>
                        <div className="flex items-center gap-2">
                            <Brain className="h-8 w-8 text-thinker-600" />
                            <CardTitle className="text-thinker-700">Thinker Agent</CardTitle>
                        </div>
                    </CardHeader>
                    <CardContent>
                        <CardDescription className="text-base">
                            Evaluates semantic importance and novelty. Focuses on "what matters conceptually"
                            using transformer-based models to understand deep semantic content.
                        </CardDescription>
                    </CardContent>
                </Card>

                <Card className="border-curator-200 hover:shadow-lg transition-shadow">
                    <CardHeader>
                        <div className="flex items-center gap-2">
                            <Database className="h-8 w-8 text-curator-600" />
                            <CardTitle className="text-curator-700">Curator Agent</CardTitle>
                        </div>
                    </CardHeader>
                    <CardContent>
                        <CardDescription className="text-base">
                            Evaluates practical relevance and utility. Focuses on "what is useful to store"
                            using engineered features and heuristics for decision-making.
                        </CardDescription>
                    </CardContent>
                </Card>

                <Card className="border-slate-200 hover:shadow-lg transition-shadow">
                    <CardHeader>
                        <div className="flex items-center gap-2">
                            <GitMerge className="h-8 w-8 text-slate-600" />
                            <CardTitle>Negotiation</CardTitle>
                        </div>
                    </CardHeader>
                    <CardContent>
                        <CardDescription className="text-base">
                            Agents debate or use weighted strategies to decide: Store, Discard, or Summarize.
                            Combines semantic depth with practical utility for optimal decisions.
                        </CardDescription>
                    </CardContent>
                </Card>
            </div>
        </div>
    );
};

export default Home;

import React from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '../ui/Card';
import { cn } from '../../lib/utils';

interface ScoreCardProps {
    agent: 'thinker' | 'curator';
    score: number;
    confidence?: number;
    explanation?: string;
    className?: string;
}

const ScoreCard: React.FC<ScoreCardProps> = ({ agent, score, confidence, explanation, className }) => {
    const isThinker = agent === 'thinker';
    const colorClass = isThinker ? 'text-thinker-dark' : 'text-curator-dark';
    const bgClass = isThinker ? 'bg-thinker-light' : 'bg-curator-light';
    const barColor = isThinker ? 'bg-thinker' : 'bg-curator';

    return (
        <Card className={cn("overflow-hidden", className)}>
            <CardHeader className={cn("pb-2", bgClass)}>
                <CardTitle className={cn("capitalize flex justify-between items-center", colorClass)}>
                    {agent}
                    <span className="text-3xl font-bold">{score.toFixed(2)}</span>
                </CardTitle>
            </CardHeader>
            <CardContent className="pt-4 space-y-4">
                <div className="space-y-1">
                    <div className="flex justify-between text-sm text-muted-foreground">
                        <span>Score</span>
                        <span>{(score * 100).toFixed(0)}%</span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-secondary">
                        <div
                            className={cn("h-full rounded-full transition-all", barColor)}
                            style={{ width: `${score * 100}%` }}
                        />
                    </div>
                </div>

                {confidence !== undefined && (
                    <div className="space-y-1">
                        <div className="flex justify-between text-sm text-muted-foreground">
                            <span>Confidence</span>
                            <span>{(confidence * 100).toFixed(0)}%</span>
                        </div>
                        <div className="h-2 w-full rounded-full bg-secondary">
                            <div
                                className="h-full rounded-full bg-slate-400 transition-all"
                                style={{ width: `${confidence * 100}%` }}
                            />
                        </div>
                    </div>
                )}

                {explanation && (
                    <div className="mt-4 rounded-md bg-muted p-3 text-sm">
                        <p className="font-medium mb-1">Rationale:</p>
                        <p className="text-muted-foreground">{explanation}</p>
                    </div>
                )}
            </CardContent>
        </Card>
    );
};

export default ScoreCard;

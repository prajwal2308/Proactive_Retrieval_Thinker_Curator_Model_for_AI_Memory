import React, { useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import { Save } from 'lucide-react';

const Settings: React.FC = () => {
    const [weights, setWeights] = useState({ thinker: 0.5, curator: 0.5 });
    const [apiUrl, setApiUrl] = useState(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8001/api');

    const handleSave = () => {
        // In a real app, this would save to a context or local storage
        localStorage.setItem('tc_weights', JSON.stringify(weights));
        localStorage.setItem('tc_api_url', apiUrl);
        alert('Settings saved!');
    };

    return (
        <div className="space-y-6 max-w-2xl mx-auto">
            <h1 className="text-3xl font-bold tracking-tight">Settings</h1>

            <Card>
                <CardHeader>
                    <CardTitle>Negotiation Strategy</CardTitle>
                    <CardDescription>Configure how agents influence the final decision</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div className="space-y-2">
                        <label className="text-sm font-medium">Thinker Weight (Semantic Importance)</label>
                        <div className="flex items-center gap-4">
                            <input
                                type="range"
                                min="0"
                                max="1"
                                step="0.1"
                                value={weights.thinker}
                                onChange={(e) => setWeights({ ...weights, thinker: parseFloat(e.target.value) })}
                                className="w-full"
                            />
                            <span className="font-mono w-12 text-right">{weights.thinker}</span>
                        </div>
                    </div>

                    <div className="space-y-2">
                        <label className="text-sm font-medium">Curator Weight (Practical Relevance)</label>
                        <div className="flex items-center gap-4">
                            <input
                                type="range"
                                min="0"
                                max="1"
                                step="0.1"
                                value={weights.curator}
                                onChange={(e) => setWeights({ ...weights, curator: parseFloat(e.target.value) })}
                                className="w-full"
                            />
                            <span className="font-mono w-12 text-right">{weights.curator}</span>
                        </div>
                    </div>
                </CardContent>
            </Card>

            <Card>
                <CardHeader>
                    <CardTitle>System Configuration</CardTitle>
                    <CardDescription>Connection settings</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div className="space-y-2">
                        <label className="text-sm font-medium">API Base URL</label>
                        <Input
                            value={apiUrl}
                            onChange={(e) => setApiUrl(e.target.value)}
                            placeholder="http://localhost:8001/api"
                        />
                        <p className="text-xs text-muted-foreground">
                            Requires page reload to take effect if changed.
                        </p>
                    </div>
                </CardContent>
            </Card>

            <div className="flex justify-end">
                <Button onClick={handleSave} className="gap-2">
                    <Save className="h-4 w-4" /> Save Changes
                </Button>
            </div>
        </div>
    );
};

export default Settings;

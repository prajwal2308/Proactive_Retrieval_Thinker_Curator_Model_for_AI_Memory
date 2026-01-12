import React, { useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, LineChart, Line } from 'recharts';
import { Upload, FileJson } from 'lucide-react';

// Updated with actual model performance data
const MOCK_METRICS = {
    f1_scores: [
        { name: 'Logistic Regression', precision: 0.9145, recall: 0.5494, f1: 0.6864 },
        { name: 'Random Forest', precision: 1.0000, recall: 0.4190, f1: 0.5905 },
        { name: 'XGBoost', precision: 0.965, recall: 0.65, f1: 0.725 },
        { name: 'DeBERTa-v3-base', precision: 0.80, recall: 0.75, f1: 0.775 },
        { name: 'Hybrid (Ours)', precision: 0.85, recall: 0.80, f1: 0.825 },
    ],
    npdcg: [
        { k: 1, baseline: 0.60, ours: 0.85 },
        { k: 3, baseline: 0.55, ours: 0.82 },
        { k: 5, baseline: 0.52, ours: 0.78 },
        { k: 10, baseline: 0.48, ours: 0.75 },
    ]
};

const Evaluation: React.FC = () => {
    const [metrics, setMetrics] = useState<any>(MOCK_METRICS);
    const [fileName, setFileName] = useState<string>('');

    const handleFileUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
        const file = event.target.files?.[0];
        if (file) {
            setFileName(file.name);
            const reader = new FileReader();
            reader.onload = (e) => {
                try {
                    const json = JSON.parse(e.target?.result as string);
                    setMetrics(json);
                } catch (error) {
                    console.error('Invalid JSON file');
                    alert('Invalid JSON file');
                }
            };
            reader.readAsText(file);
        }
    };

    return (
        <div className="space-y-6">
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                <div>
                    <h1 className="text-3xl font-bold tracking-tight">Evaluation Metrics</h1>
                    <p className="text-muted-foreground">Performance comparison of memory selection strategies</p>
                </div>
                <div className="flex items-center gap-2">
                    <Input
                        type="file"
                        accept=".json"
                        className="hidden"
                        id="metrics-upload"
                        onChange={handleFileUpload}
                    />
                    <label htmlFor="metrics-upload">
                        <Button variant="outline" className="cursor-pointer" asChild>
                            <span>
                                <Upload className="mr-2 h-4 w-4" />
                                Upload Metrics JSON
                            </span>
                        </Button>
                    </label>
                    {fileName && <span className="text-sm text-muted-foreground flex items-center"><FileJson className="h-3 w-3 mr-1" /> {fileName}</span>}
                </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <Card>
                    <CardHeader>
                        <CardTitle>Model Performance (F1 Score)</CardTitle>
                        <CardDescription>Precision, Recall, and F1 comparison</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <div className="h-[300px] w-full">
                            <ResponsiveContainer width="100%" height="100%">
                                <BarChart data={metrics.f1_scores}>
                                    <CartesianGrid strokeDasharray="3 3" />
                                    <XAxis dataKey="name" />
                                    <YAxis domain={[0, 1]} />
                                    <Tooltip />
                                    <Legend />
                                    <Bar dataKey="precision" fill="#8884d8" name="Precision" />
                                    <Bar dataKey="recall" fill="#82ca9d" name="Recall" />
                                    <Bar dataKey="f1" fill="#ffc658" name="F1 Score" />
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                    </CardContent>
                </Card>

                <Card>
                    <CardHeader>
                        <CardTitle>Ranking Quality (npDCG)</CardTitle>
                        <CardDescription>Normalized Discounted Cumulative Gain @ k</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <div className="h-[300px] w-full">
                            <ResponsiveContainer width="100%" height="100%">
                                <LineChart data={metrics.npdcg}>
                                    <CartesianGrid strokeDasharray="3 3" />
                                    <XAxis dataKey="k" label={{ value: 'k', position: 'insideBottomRight', offset: -5 }} />
                                    <YAxis domain={[0, 1]} />
                                    <Tooltip />
                                    <Legend />
                                    <Line type="monotone" dataKey="baseline" stroke="#8884d8" name="Baseline" />
                                    <Line type="monotone" dataKey="ours" stroke="#82ca9d" strokeWidth={2} name="Thinker-Curator" />
                                </LineChart>
                            </ResponsiveContainer>
                        </div>
                    </CardContent>
                </Card>
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Summary Statistics</CardTitle>
                </CardHeader>
                <CardContent>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                        <div className="p-4 border rounded-lg bg-slate-50">
                            <div className="text-sm text-muted-foreground">Best F1 Score</div>
                            <div className="text-2xl font-bold text-green-600">
                                {Math.max(...(metrics.f1_scores?.map((m: any) => m.f1) || [0])).toFixed(3)}
                            </div>
                        </div>
                        <div className="p-4 border rounded-lg bg-slate-50">
                            <div className="text-sm text-muted-foreground">Avg Precision</div>
                            <div className="text-2xl font-bold text-blue-600">
                                {(metrics.f1_scores?.reduce((acc: number, curr: any) => acc + curr.precision, 0) / (metrics.f1_scores?.length || 1)).toFixed(3)}
                            </div>
                        </div>
                        <div className="p-4 border rounded-lg bg-slate-50">
                            <div className="text-sm text-muted-foreground">Improvement over Baseline</div>
                            <div className="text-2xl font-bold text-purple-600">
                                {metrics.f1_scores && metrics.f1_scores.length > 0 ? (
                                    ((Math.max(...metrics.f1_scores.map((m: any) => m.f1)) - 
                                      (metrics.f1_scores.find((m: any) => m.name === 'Logistic Regression')?.f1 || 0.6864)) * 100).toFixed(1) + '%'
                                ) : '0%'}
                            </div>
                        </div>
                    </div>
                </CardContent>
            </Card>
        </div>
    );
};

export default Evaluation;

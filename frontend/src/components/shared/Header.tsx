import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Brain } from 'lucide-react';

const Header: React.FC = () => {
    const location = useLocation();

    const navItems = [
        { path: '/demo', label: 'Negotiate' },
        { path: '/comparison', label: 'Single Comparison' },
        { path: '/conversation', label: 'Multi-Turn Chat' },
        { path: '/memory', label: 'Memory' },
        { path: '/evaluation', label: 'Evaluation' },
        { path: '/settings', label: 'Settings' },
    ];

    const isActive = (path: string) => location.pathname === path;

    return (
        <header className="sticky top-0 z-50 w-full border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
            <div className="container mx-auto max-w-[95%] px-2 sm:px-3 lg:px-4 flex h-16 items-center">
                <Link to="/" className="flex items-center space-x-2 flex-shrink-0">
                    <Brain className="h-6 w-6 text-thinker-600" />
                    <span className="font-bold text-xl">Thinker-Curator</span>
                </Link>

                <nav className="flex items-center space-x-6 text-sm font-medium mx-auto">
                    {navItems.map((item) => (
                        <Link
                            key={item.path}
                            to={item.path}
                            className={`transition-colors hover:text-foreground/80 ${isActive(item.path)
                                    ? 'text-foreground font-semibold'
                                    : 'text-foreground/60'
                                }`}
                        >
                            {item.label}
                        </Link>
                    ))}
                </nav>
            </div>
        </header>
    );
};

export default Header;

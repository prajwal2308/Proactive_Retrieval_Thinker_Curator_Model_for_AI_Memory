import React from 'react';
import Header from './Header';
import Footer from './Footer';

interface LayoutProps {
    children: React.ReactNode;
}

const Layout: React.FC<LayoutProps> = ({ children }) => {
    return (
        <div className="flex min-h-screen flex-col">
            <Header />
            <main className="flex-1 container mx-auto max-w-[95%] px-2 sm:px-3 lg:px-4 py-6">
                {children}
            </main>
            <Footer />
        </div>
    );
};

export default Layout;

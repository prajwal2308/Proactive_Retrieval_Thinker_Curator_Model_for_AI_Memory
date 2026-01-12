import { render, screen } from '@testing-library/react';
import ScoreCard from '../ScoreCard';

describe('ScoreCard', () => {
    it('renders thinker score correctly', () => {
        render(<ScoreCard agent="thinker" score={0.85} />);
        expect(screen.getByText('thinker')).toBeInTheDocument();
        expect(screen.getByText('0.85')).toBeInTheDocument();
        expect(screen.getByText('85%')).toBeInTheDocument();
    });

    it('renders curator score correctly', () => {
        render(<ScoreCard agent="curator" score={0.42} />);
        expect(screen.getByText('curator')).toBeInTheDocument();
        expect(screen.getByText('0.42')).toBeInTheDocument();
        expect(screen.getByText('42%')).toBeInTheDocument();
    });

    it('renders explanation when provided', () => {
        render(<ScoreCard agent="thinker" score={0.9} explanation="Test explanation" />);
        expect(screen.getByText('Test explanation')).toBeInTheDocument();
    });
});

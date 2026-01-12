import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { vi } from 'vitest';
import Demo from '../Demo';
import { api } from '../../services/api';

// Mock API
vi.mock('../../services/api', () => ({
    api: {
        post: vi.fn(),
    },
}));

describe('Demo Page', () => {
    beforeEach(() => {
        vi.clearAllMocks();
    });

    it('renders input area and negotiate button', () => {
        render(<Demo />);
        expect(screen.getByPlaceholderText(/Enter conversation text/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /Negotiate Decision/i })).toBeInTheDocument();
    });

    it('disables button when input is empty', () => {
        render(<Demo />);
        const button = screen.getByRole('button', { name: /Negotiate Decision/i });
        expect(button).toBeDisabled();
    });

    it('enables button when input is provided', () => {
        render(<Demo />);
        const input = screen.getByPlaceholderText(/Enter conversation text/i);
        fireEvent.change(input, { target: { value: 'Test input' } });
        const button = screen.getByRole('button', { name: /Negotiate Decision/i });
        expect(button).not.toBeDisabled();
    });

    it('calls API and displays results on negotiation', async () => {
        const mockResponse = {
            data: {
                thinker_score: 0.8,
                curator_score: 0.6,
                final_score: 0.7,
                decision: 'store',
                rationale: 'Test rationale',
                strategy_used: 'weighted'
            }
        };
        (api.post as any).mockResolvedValue(mockResponse);

        render(<Demo />);
        const input = screen.getByPlaceholderText(/Enter conversation text/i);
        fireEvent.change(input, { target: { value: 'Test input' } });

        const button = screen.getByRole('button', { name: /Negotiate Decision/i });
        fireEvent.click(button);

        await waitFor(() => {
            expect(api.post).toHaveBeenCalledWith('/agents/negotiate', expect.any(Object));
        });

        expect(screen.getByText('Final Decision: STORE')).toBeInTheDocument();
        expect(screen.getByText('Test rationale')).toBeInTheDocument();
    });
});

import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Layout from './components/shared/Layout';
import Home from './pages/Home';
import Demo from './pages/Demo';
import Memory from './pages/Memory';
import Evaluation from './pages/Evaluation';
import Settings from './pages/Settings';
import ProxyComparison from './pages/ProxyComparison';
import ConversationComparison from './pages/ConversationComparison';

function App() {
  return (
    <Router>
      <Layout>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/demo" element={<Demo />} />
          <Route path="/memory" element={<Memory />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="/comparison" element={<ProxyComparison />} />
          <Route path="/conversation" element={<ConversationComparison />} />
        </Routes>
      </Layout>
    </Router>
  );
}

export default App;

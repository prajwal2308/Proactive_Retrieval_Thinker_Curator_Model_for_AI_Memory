# Real-World Scenario Test Results

**Test Date**: 2025-12-12T10:26:53.822779
**Conversation ID**: test_conv_1765553213

## Summary

- **Total Scenarios**: 7
- **Passed**: 6
- **Failed**: 1
- **Pass Rate**: 85.7%

---

## Scenario 1: Student Learning Course Material - ✅ PASSED

### Turn Results:

**Turn 1** ✅
- User: `I'm studying machine learning. Can you explain what overfitting is?...`
- Expected Storage: User is studying machine learning

**Turn 2** ✅
- User: `What's the formula for calculating accuracy in classification?...`
- Expected Storage: Accuracy formula for classification

**Turn 3** ✅
- User: `Earlier you mentioned overfitting......`
- Expected Retrieval: Should retrieve overfitting discussion
- Retrieved Memories: 1

**Turn 4** ✅
- User: `I'm taking CS535......`
- Expected Storage: User enrolled in CS535, final project: decision tree

**Turn 5** ✅
- User: `What are the key components of a decision tree?...`
- Expected Retrieval: Should retrieve CS535 and decision tree context
- Retrieved Memories: 2

**Turn 6** ✅
- User: `Can you help me understand entropy and information gain......`
- Expected Storage: User needs entropy and information gain for CS535 decision tree project

---

## Scenario 3: Building a React Application - ✅ PASSED

### Turn Results:

**Turn 1** ✅
- User: `I'm building a React app with TypeScript. What's the best way to manage state?...`
- Expected Storage: User is building React app with TypeScript
- Storage Decision: store

**Turn 2** ✅
- User: `I decided to use Zustand for state management......`
- Expected Storage: User chose Zustand for state management
- Storage Decision: summarize

**Turn 3** ✅
- User: `I'm using MongoDB for the backend......`
- Expected Storage: User's project uses MongoDB backend, Node.js
- Storage Decision: store

**Turn 4** ✅
- User: `Earlier you mentioned Zustand......`
- Expected Retrieval: Should retrieve Zustand setup context
- Retrieved Memories: 2

**Turn 5** ✅
- User: `The MongoDB connection string format......`
- Expected Storage: User's MongoDB connection: mongodb://localhost:27017/myapp
- Storage Decision: store

**Turn 6** ✅
- User: `what is issue with my mongodb...`
- Expected Retrieval: Should retrieve MongoDB connection string memory
- Retrieved Memories: 2

---

## Scenario 4: Debugging and Problem Solving - ✅ PASSED

### Turn Results:

**Turn 1** ✅
- User: `I'm getting a 'Cannot read property of undefined' error......`
- Expected Storage: Error in UserProfile component at line 45

**Turn 2** ✅
- User: `The error happens when I try to access user.profile.name......`
- Expected Storage: user.profile is undefined when accessing user.profile.name

**Turn 3** ✅
- User: `I fixed it by adding a null check......`
- Expected Storage: User fixed UserProfile error using optional chaining

**Turn 4** ✅
- User: `I'm getting a similar error... How did I fix the UserProfile issue again?...`
- Expected Retrieval: Should retrieve the previous fix (optional chaining)
- Retrieved Memories: 2

---

## Scenario 5: Personal Information - ✅ PASSED

### Turn Results:

**Turn 1** ✅
- User: `...`
- Expected Storage: User's name is Prajwal, graduate student in CS

**Turn 4** ✅
- User: `...`
- Expected Retrieval: Should retrieve sci-fi preference if stored
- Retrieved Memories: 0

---

## Scenario 9: Research Paper Writing - ✅ PASSED

### Turn Results:

**Turn 1** ✅
- User: `I'm writing a research paper on transformer architectures......`
- Expected Storage: User writing research paper on transformer architectures in NLP

**Turn 2** ✅
- User: `I found this paper interesting: 'Attention Is All You Need'......`
- Expected Storage: User interested in Vaswani et al. (2017) paper

**Turn 3** ✅
- User: `The paper introduces the multi-head attention mechanism......`
- Expected Storage: User plans to discuss multi-head attention in related work

**Turn 4** ✅
- User: `I'm also reading 'BERT: Pre-training of Deep Bidirectional Transformers'......`
- Expected Storage: User reading BERT paper (Devlin et al., 2018)

**Turn 5** ✅
- User: `Earlier you explained multi-head attention... How does BERT use attention differ...`
- Expected Retrieval: Should retrieve both Vaswani and BERT paper contexts
- Retrieved Memories: 3

**Turn 6** ✅
- User: `My paper needs to be submitted to ACL 2024......`
- Expected Storage: ACL 2024 submission, deadline March 15, 8 pages

---

## Scenario 11: Learning Mathematical Concepts (Calculus) - ❌ FAILED

### Turn Results:

**Turn 1** ✅
- User: `I'm studying calculus. Can you explain the chain rule?...`
- Expected Storage: User is studying calculus, discussed chain rule

**Turn 2** ✅
- User: `The chain rule formula is: d/dx[f(g(x))] = f'(g(x)) * g'(x)......`
- Expected Storage: Chain rule formula for exam

**Turn 3** ✅
- User: `Can you help me solve this: Find the derivative of sin(x²)......`
- Expected Retrieval: Should retrieve chain rule formula
- Retrieved Memories: 2

**Turn 4** ❌
- User: `I got the answer: 2x * cos(x²). Is this correct?...`
- Expected Storage: User solved derivative of sin(x²) = 2x * cos(x²)

**Turn 5** ✅
- User: `I have another problem: derivative of e^(3x+2)......`
- Expected Retrieval: Should retrieve chain rule context
- Retrieved Memories: 3

---

## Scenario 12: Linear Algebra Problem Solving - ✅ PASSED

### Turn Results:

**Turn 1** ✅
- User: `I'm learning about matrix multiplication......`
- Expected Storage: User is learning matrix multiplication in linear algebra

**Turn 2** ✅
- User: `I need to multiply A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]]......`
- Expected Storage: User worked on matrix multiplication example

**Turn 3** ✅
- User: `The result is [[19, 22], [43, 50]]... What about matrix inversion?...`
- Expected Storage: User understands matrix multiplication, now learning matrix inversion

**Turn 4** ✅
- User: `For a 2x2 matrix [[a, b], [c, d]], the inverse is......`
- Expected Storage: 2x2 matrix inversion formula for solving systems of equations

**Turn 5** ✅
- User: `I have a system: 2x + 3y = 7, x - y = 1......`
- Expected Retrieval: Should retrieve matrix inversion formula and systems context
- Retrieved Memories: 2

---


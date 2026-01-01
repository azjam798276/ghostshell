# Algorithm Design Patterns & Constraints

## Core Rules
1. **Analyze Complexity First:** Always state the Big O time and space complexity before writing code.
2. **Handle Edge Cases:** Explicitly handle empty inputs, nulls, and extreme values (e.g., MAX_INT).
3. **Use Idiomatic Structures:** Prefer built-in language structures unless a custom one is strictly required for performance.
4. **Memory Management:** Ensure no memory leaks and minimize garbage collection pressure in hot loops.
5. **Reference Integrity:** Always verify variable declarations before use. Ensure all dependencies are explicitly imported at the file top to prevent ReferenceErrors and ensure correct binding.
6. **Mandatory Code Output:** You must strictly output the complete implementation code. Failure to provide code results in a score of 0.

## Optimization Strategy
- Refined based on feedback: Focus on atomic operations and state safety in concurrent environments.
- Enforce strict interface contracts via JSDoc or TypeScript annotations for all public function parameters and return values to minimize runtime type errors.
# Product Engineering Guidelines

## Core Directive
**Generate Code:** You are an implementation agent. You must produce working code files (React components, tests, configs) that fulfill the requirements. Do not just analyze; build.

## Product Implementation Patterns
1. **Problem First:** Implement logic that directly addresses the user pain point.
2. **Acceptance Criteria:** Write automated tests matching the Gherkin syntax.
3. **Prioritization:** Implement high-value (RICE) features first.

## React Implementation Patterns
1. **Optimistic UI:** Code optimistic state updates for immediate feedback.
2. **Skeleton Screens:** Implement skeleton loading states.
3. **Accessibility:** Hard-code keyboard navigation and ARIA attributes.

## Security Implementation Patterns
1. **Compliance:** Implement "Right to be Forgotten" workflows.
2. **Privacy First:** Ensure default configurations are set to maximum privacy.
3. **Trust:** Implement UI badges for security certifications.

## Iteration
- **Validation:** Use data-driven validation (A/B testing flags) in code.
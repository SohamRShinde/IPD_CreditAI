import { describe, expect, it } from "vitest";
import { emi, inrShort, pct, signed } from "./format";

describe("format helpers", () => {
  it("computes EMI with the same formula as the risk engine", () => {
    // P = 5,00,000 at 12% for 36 months -> 16,607.15
    expect(emi(500000, 0.12, 36)).toBeCloseTo(16607.15, 1);
    expect(emi(120000, 0, 12)).toBe(10000);
  });

  it("formats rupees in lakh and crore", () => {
    expect(inrShort(250000)).toBe("₹2.50 L");
    expect(inrShort(32000000)).toBe("₹3.20 Cr");
  });

  it("formats percentages and signed deltas", () => {
    expect(pct(0.1234)).toBe("12.3%");
    expect(pct(null)).toBe("—");
    expect(signed(0.0171)).toBe("+0.017");
  });
});

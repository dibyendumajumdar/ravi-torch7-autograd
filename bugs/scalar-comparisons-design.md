# Keep scalar comparisons boolean during differentiation

Proposed fix for [issue #1](https://github.com/dibyendumajumdar/ravi-torch7-autograd/issues/1)
at revision `05bd6ea`. Cover direct evaluation and the first trace of each
optimized derivative. Reusing an optimized trace after a branch condition
changes is a separate problem.

## Failure and reproducer

When the sum is 9, `ad.util.lt(s, 3)` should be false. Plain evaluation
returns 9. Both differentiation modes instead return 27 with gradient 3
where the correct gradient is 1. This happens on the first call, far from
the threshold. The following probe counts non-boolean results and incorrect
value or gradient pairs for all five helpers.

```lua
require 'torch'
local ad = require 'autograd'
for _, optimize in ipairs{false, true} do
   local wrapped, wrong = 0, 0
   for _, op in ipairs{'lt', 'le', 'gt', 'ge', 'eq'} do
      for _, n in ipairs{1, 3, 9} do
         local x = torch.DoubleTensor{n}
         local function f(x)
            local s = torch.sum(x)
            local b = ad.util[op](s, 3)
            if type(b) ~= 'boolean' then wrapped = wrapped + 1 end
            if b then return 3 * s end
            return s
         end
         local expected = f(x)
         local grad, value = ad(f, {optimize = optimize})(x)
         if value ~= expected or grad[1] ~= expected / n then wrong = wrong + 1 end
      end
   end
   print(optimize, wrapped, wrong)
end
```

## Cause

[util.lua](../src/util.lua) already unwraps both operands with `getValue`.
It reads the scalar from a direct node or a code generation value and
passes plain numbers through. The Lua comparison returns a boolean.

The util registrations in [gradfuns.lua](../src/gradfuns.lua) declare each
comparison as a differentiable operation with `zeroGradient(2)`. During
differentiation the runtime wraps the result in a DirectNode or Value.
Even when the stored boolean is false, Lua treats the enclosing table as
true. A zero gradient rule affects backward propagation only. The wrong
branch has already executed by then.

## Proposed change

In the `overload.module("util", util, ...)` block of gradfuns.lua, replace
only the five comparison registrations following `module.gradient("cat", ...)`
with this declaration.

```lua
   -- Scalar predicates unwrap their operands and must return Lua booleans.
   module.ignore("lt", "le", "gt", "ge", "eq")
```

[overload.lua](../src/overload.lua) marks ignored names as supported without
adding them to the list of functions replaced at installation. The util block
currently has no defaultUnsupported call, so removing the five registrations
alone would also work. Explicit ignore records the intent and protects the
helpers if a default handler is added later.

The predicate reads scalar values without replacing the original operands.
Operations in the selected branch still use the tracked scalar and contribute
its gradient. No predicate node or derivative is needed. Leave the separate
Torch tensor comparisons, zeroGradient helper, runtimes, signature generation
and cache untouched. The existing optimized control-flow warning still applies.

## Design check

On Debian under WSL with Ravi, the probe gave these counts in a temporary
copy of the checkout. Only the util registrations changed for the experiment.

| Mode | Non-booleans before | Wrong pairs before | Non-booleans after | Wrong pairs after |
| --- | ---: | ---: | ---: | ---: |
| Direct | 15 | 8 | 0 | 0 |
| Optimized, fresh trace | 15 | 8 | 0 | 0 |

The seven true conditions happened to select the correct branch before the
change. Checking the result type catches the bug on those cases too.

## Regression plan

1. In [test/test.lua](../test/test.lua), add a deterministic scalar comparison
   test to the existing suite run under both mode prefixes. Use the following
   independent expectations for the left operand compared with 3.

   | Left operand | lt | le | gt | ge | eq |
   | ---: | --- | --- | --- | --- | --- |
   | 1 | true | true | false | false | false |
   | 3 | false | true | false | true | true |
   | 9 | false | false | true | true | false |

2. Construct a fresh derivative for every case. Look up the helper through
   `autograd.util[op]` inside the differentiated function. Saving the function
   before overload installation could bypass the bug. Capture the condition
   during differentiation and assert its type and exact value after the call.
   Check the returned value and gradient against the table. For true expect
   `3*n` and 3, for false expect `n` and 1. Include a tracked right operand
   and two tracked operands to exercise unwrapping on both sides.
3. At equality check the selected branch's recorded derivative only. A central
   difference across a branch boundary is not a valid reference. In the
   existing LessThan test use `gradcheckConstant` for the two supplied matrices
   so their sums stay near 9 and 0.9 during the numerical probes. The current
   `gradcheck` overwrites them with random entries.
4. Verify tensor comparisons still return their expected masks. Confirm the
   new tests fail on the original checkout, then run the focused cases and
   full autograd suite on Windows and Debian with Lua 5.5, Ravi interpreted
   and Ravi JIT auto. Record any existing unrelated failures separately.
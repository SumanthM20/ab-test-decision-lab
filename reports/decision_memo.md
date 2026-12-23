# Decision memo: which e-mail should we send?

**Recommendation: ship the Mens e-mail to all customers who bought in the last 12 months.** Do not limit it to a
model-selected group yet, and keep a random 10% of customers without e-mail so we can measure longer-term effects.

## What we tested
64,000 customers were split at random into three equal groups: Mens e-mail, Womens e-mail, no e-mail. We tracked
visits, purchases and spend for two weeks. The groups were the right size and looked alike beforehand.

## What we expect to gain
| Per 1,000 customers, compared with no e-mail | Mens e-mail | Womens e-mail |
|---|---|---|
| Extra visits | 77 (70 to 83) | 45 (39 to 52) |
| Extra buyers | 6.8 (5.0 to 8.6) | 3.1 (1.5 to 4.7) |
| Extra sales | $770 ($485 to $1,055) | $424 ($169 to $680) |
| **Extra profit** | **$298 ($184 to $412)** | **$160 ($58 to $262)** |

Ranges are 95% confidence intervals. For one send to 64,000 customers, the Mens e-mail is worth about **$19,000**
in profit, with a plausible range of $12,000 to $26,000. The Mens e-mail beat the Womens e-mail by $138 per 1,000
customers ($13 to $263). That lead is likely real but its size is uncertain.

**The gain comes from more buyers, not bigger orders.** Buyers spent about $114 on average with no e-mail and $114 with
the Mens e-mail.

**These profits rest on two assumptions, not data: 40% gross margin and $0.01 per e-mail.** Please confirm both.
At a 40% margin the Mens e-mail pays for itself on average up to a cost of $0.31 per e-mail, and up to $0.19 at the
cautious end of the range.

## Why not target only the best customers?
We trained two models to find customers who respond most, and tested them on customers they had not seen. Mailing only
the top half was profitable, but earned less than e-mailing everyone, because e-mail costs almost nothing and the other
half also buys more.

| Profit per 1,000 customers | Compared with no e-mail | Compared with e-mailing everyone | Typical gap in 20 repeat checks |
|---|---|---|---|
| Top half, model of spend | $149 ($50 to $249) | $168 less ($42 to $294 less) | $147 less |
| Top half, model of visits | $222 ($102 to $342) | $95 less ($201 less to $11 more) | $147 less |

The 20 repeat checks divide up the same customers in different ways. They show the result is stable, but they are not
20 independent confirmations.

## Risks
- **Unsubscribes and list fatigue were not measured.** Two weeks of extra sales may also include purchases that
  customers would have made later anyway.
- **One send, one season, 2008 data.** Repeated sends will probably earn less each time.
- **We picked the winner using the same data that measured it**, so expect the real gain to be somewhat smaller.

## Next test
Send the Mens e-mail on a regular schedule for 8 to 12 weeks against the 10% no-e-mail group. Track profit after
returns, unsubscribes and complaints. Agree in advance when we will look at the results, and stop early only under a
rule that allows for repeated looks. Roll back if profit per customer falls below the no-e-mail group.

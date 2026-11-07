COS 424 Milestone 2: Eric Chen, Patrick Chen, Heidi Hu, Timothy Li

**Project title:**
Who Rode the Reddit Crypto Boom?

**An abstract of roughly 150 words describing the project idea, motivation, and goals:**
Our project idea is to analyze the change in the demographic make-up of users in the most popular cryptocurrency subreddits during the 2017 and 2021 cryptocurrency booms, using comment data taken before and during each boom and using social dimension scoring methodology from the Nature paper “Quantifying social organization and political polarization in online platforms.”
The motivation for this project idea came from repeated attempts to find a burning question to answer using Reddit financial subreddits and social dimension scoring. We considered (1) regressing each subreddit’s FOG readability score with each of its social dimensions and (2) trying to correlate calls made on the subreddit with events on the stock market before landing on the idea of using the social dimension scoring methodology to analyze social changes in the crypto subreddits, an idea which to us appeared significantly more focused and interesting.
Specifically, our goals are to state the measurable change, or lack thereof, in the social dimensions of age, gender, and partisanship in r/CryptoCurrency, r/Bitcoin, r/ethereum, r/btcr/ethtrader, r/dogecoin, r/CryptoMarkets, r/CryptoMoonShots, r/SatoshiStreetBets, and r/altcoin.
Relevant past literature includes the paper "From HODL to MOON."** by Papadamou et al. (2023). It covers 122 crypto subreddits from 2005 to Aug 2022. Though they count new users and measure month-to-month user overlap and interpret the fluctuations as crypto going mainstream, they don’t actually track or examine who newcomers are, something we do. Additionally, their methodology of backtesting builds in look-ahead bias. By analyzing the social dimensions of the new-comers, our project is bringing something new to the table.
**The research questions you plan to answer:**
During the 2017 and 2021 cryptocurrency booms, in r/CryptoCurrency, r/Bitcoin, r/ethereum, r/btc, r/ethtrader, r/dogecoin, r/CryptoMarkets, r/CryptoMoonShots, r/SatoshiStreetBets, and r/altcoin, to what extent were the newly-joined users (1) male, (2) young, and (3) right-leaning?
**A description of the dataset you are using:**
Our dataset are all Reddit comments in the 10 subreddits: r/CryptoCurrency, r/Bitcoin, r/ethereum, r/btc, r/ethtrader, r/dogecoin, r/CryptoMarkets, r/CryptoMoonShots, r/SatoshiStreetBets, r/altcoin from December of 2025 to August of 2022, taken from Arctic Shift Reddit comments (Hugging Face open-index/arctic). Each row corresponds to a comment, for all the comments. The columns are id, author, subreddit, body, score, created_utc, created_at, body_length, link_id, parent_id, distinguished, author_flair_text. The bulk of our analysis draws from this data.
We are also making use of the data from https://www.nature.com/articles/s41586-021-04167-x
which assigns social dimension scores to ~10,000 subreddits. Each row is one subreddit, and the columns are the social dimensions of age, gender, partisan, affluence, sociality, edginess, and time. We use the numbers in this data to score the members of the 10 subreddits above.

**Any additional datasets you plan to use, if applicable:**
We are looking at possibly using crypto market datasets to obtain crypto coin pricings. We have started looking into yfinance and Binance public archives as possible avenues to get these pricings. yfinance includes daily pricings of crypto coins while the Binance public archive includes 1 and 5 minute candles (which summarizes the opening, closing, highest, and lowest prices in that period).

**The methods you plan to apply:**
Obtaining Data: We use the Arctic Shift Reddit archive, accessed through a Parquet mirror on Hugging Face covering December 2005 - August 2022. Queries run remotely with DuckDB and read only the author and subreddit columns needed. This avoids downloading massive amounts of comment text. 
For our initial feasibility analysis, we are tracking the 10 most active cryptocurrency subreddits: r/CryptoCurrency, r/Bitcoin, r/ethereum, r/btc, r/ethtrader, r/dogecoin, r/CryptoMarkets, r/CryptoMoonShots, r/SatoshiStreetBets and r/altcoin
We obtain the subreddit-specific scores used to quantify the social dimensions of users via the published community scores of “Quantifying social organization and political polarization in online platforms” (Waller & Anderson).  
Preprocessing: scan every Reddit comment and keep, for the tracked subreddits, the number of comments per author, subreddit. Each month is saved as its own file. We compare three groups: peak newcomers (first comment Nov 2017–Jan 2018), calm newcomers (Jun–Aug 2016), and existing users (first comment before Dec 2016, active at the peak).
Analysis: we measure retention as the share of each newcomer cohort active 1–12 months later.  For 5,000 sampled users per group, we collect all Reddit activity in the three months before entry, drop crypto subreddits, and average the published social-dimension scores of Waller & Anderson (2021), weighted by comment count. Users need at least five scored comments. We compare groups with Welch’s t-tests (Bonferroni-corrected) and Cohen’s d.

**A proposed timeline through the final project deadline:**
Week of 11/1: Complete Milestone 2

Week of 11/8: Meet to discuss next steps forward; come up with new directions to go/understand how to fix possible gaps in current analysis of crypto reddit users, inquire about plans to incorporate NLP, stock market data, and cryptocurrency evaluations during office hours with Manoel and Xiaoyan. Find a platform other than Google Colab to code together on.

Week of 11/15: Collect relevant new datasets and past literature and continue working on our research question. Group check-in meeting.

Week of 11/22: Continue working on the research question. Group check-in meeting.

Week of 11/29: Goal is to have all results computed and displayed in graphs. Substantive coding work finishes this week. Group check-in meeting.

Week of 12/6: Polish the final Jupyter notebook, address holes in research, meet to begin delegating and working on a project report. Group check-in meeting.

Week of 12/13: Create slides and finish up the final project report.

**How work will be organized within the team:**
Patrick and Heidi will continue to work on the social dimensions in crypto subreddits. This will involve analyzing the different effects of demographics on the crypto subreddit content, and on the Reddit platform as a whole. They will try to identify further correlations beyond just age and gender as well as analyzing more newcomers from across more years. Additionally, we’re considering incorporating a possible NLP aspect of the project by analyzing sentiment (e.g. optimism, bullish/bearish) and finding the most common sentiment/position of comments on cryptocurrency subreddits. Patrick and Heidi will take the lead on this. However, this thought is not fully-formed, so we will be taking this to office hours for advice.
Eric and Timothy will move to adding the cryptocurrency market data into the project. They will work on connecting new user data with relevant crypto market data during the time, and seeing if there was a causal relationship present. This will include analyzing price data and how often a specific coin is mentioned on the subreddits on a given day. Additionally, they will try to look closely at specific boom/crash moments, such as the boom in 2017 and the crash in 2022. 

**Any questions you have for the course staff, optional.**
N/A. We plan to ask questions live during office hours.

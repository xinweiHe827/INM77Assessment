#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import ast


# # 1.data loading,understanding & exploration

# In[2]:


raw_df = pd.read_csv(r'D:\Postgraduate Lessons\INM77\final assesment\listings.csv')


# In[3]:


raw_df.shape


# In[4]:


raw_df.head()


# In[5]:


raw_df.info()


# In[6]:


raw_df.describe()


# In[7]:


#Table: Variable types and missing values.
summary = pd.DataFrame({
    "dtype": raw_df.dtypes,
    "missing_pct": raw_df.isna().mean()*100
}).sort_values("missing_pct", ascending=False)

summary.to_csv(r'C:\Users\1\Desktop\table1.csv')


# In[8]:


key_vars = [
    "price",
    "availability_365",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "room_type",
    "host_listings_count"
]

raw_df[key_vars].isna().mean()*100


# ## 1.1 data cleaning and preparing

# In[9]:


df = raw_df


# In[10]:


# add some new features
# 1. translate data
df['host_since'] = pd.to_datetime(df['host_since'], errors='coerce')

# 2. reference date = max year-12-31
max_year = df['host_since'].dt.year.max()
reference_date = pd.Timestamp(f'{int(max_year)}-12-31')

# 3. Initialize to empty (explicitly stating "if it's missing, it's missing").
df['host_tenure_years'] = np.nan

# 4. Tenure is calculated only for non-missing rows (explicitly avoiding NaT).
mask = df['host_since'].notna()
df.loc[mask, 'host_tenure_years'] = (
    (reference_date - df.loc[mask, 'host_since']).dt.days // 365
)

# 5. Missing indicator variable
df['host_since_missing'] = df['host_since'].isna().astype(int)


# In[11]:


df["long_min_stay"] = (
    df[[
        "minimum_minimum_nights",
        "maximum_minimum_nights",
        "minimum_nights_avg_ntm"
    ]].max(axis=1) >= 28
).astype(int)


# In[12]:


# save is_multi_listing_host
df['host_id_count'] = (
    df.groupby('host_id')['id']
      .transform('count')
)
df['is_multi_listing_host'] = (
    df['host_id_count'] > 1
).astype(int)


# In[13]:


df.loc[df['host_is_superhost'] == 't', 'host_is_superhost_clean'] = 1
df.loc[df['host_is_superhost'] != 't', 'host_is_superhost_clean'] = 0


# In[14]:


# save high_amenities
def parse_amenities(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

df["amenities_list"] = df["amenities"].apply(parse_amenities)
df["amenities_count"] = df["amenities_list"].apply(len)
df["amenities_count"].describe()
threshold = df["amenities_count"].quantile(0.75)
df["high_amenities"] = (df["amenities_count"] > threshold).astype(int)


# In[15]:


df["high_availability"] = (df["availability_365"] > 180).astype(int)
df["availability_norm"] = df["availability_365"] / 365


# In[16]:


df.groupby('room_type')['id'].count()
df["room_type_simplified"] = df["room_type"].replace({
    "Hotel room": "Entire home/apt"
})

df["entire_home"] = (df["room_type_simplified"] == "Entire home/apt").astype(int)


# In[17]:


# df[df['bathrooms'].isnull()==1]
df['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')
df['bathrooms_missing'] = df['bathrooms'].isna().astype(int)


# In[18]:


df['price_clean'] = (
    df['price']
    .str.replace(r'[\$,]', '', regex=True)
    .astype(float)
)


# In[19]:


df['price_clean'].describe()


# In[20]:


df[df['price_clean'].isnull()==1].to_csv(r'C:\Users\1\Desktop\price_mis.csv',index=False)


# ## 1.2 deep cleaning

# In[21]:


df_model = df[df['price_clean'].notna()].copy()


# In[22]:


df_model['log_price'] = np.log(df_model['price_clean'])


# In[23]:


cols_to_drop = [
    # IDs
    "listing_id","host_name",

    # URLs & media
    "listing_url","picture_url","host_url",
    "host_thumbnail_url","host_picture_url",
    "scrape_id","source",

    # Free text
    "name","description","neighborhood_overview","host_about",

    # Dates
    "last_scraped","calendar_last_scraped",
    "first_review","last_review","host_since","calendar_updated",
    'availability_30','availability_60','availability_90','availability_365',

    # Minimum nights redundant
    "minimum_minimum_nights","maximum_minimum_nights",
    "minimum_maximum_nights","maximum_maximum_nights",
    "minimum_nights_avg_ntm","maximum_nights_avg_ntm",

    # Host counts (replaced by binary)
    "host_listings_count","calculated_host_listings_count",

    # Low value / high missing
    "license","host_acceptance_rate","host_response_rate",

    # Host listings detailed counts
    "host_total_listings_count",
    "calculated_host_listings_count_entire_homes",
    "calculated_host_listings_count_private_rooms",
    "calculated_host_listings_count_shared_rooms",

    # Geo (if unused)
    "latitude","longitude",

    # Review count redundancy
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_ly",
    "number_of_reviews_l30d",

    # High-leakage derived metrics
    'estimated_occupancy_l365d', 'estimated_revenue_l365d',

    # Raw categorical / text replaced by engineered vars
    "room_type", "property_type",
    "bathrooms_text", "amenities",

    # other
    'amenities_list','amenities_count','host_id_count','room_type_simplified',
    'host_is_superhost',"host_location", "host_response_time","host_neighbourhood",
    "host_verifications","host_has_profile_pic", "host_identity_verified","neighbourhood",
    "neighbourhood_cleansed","neighbourhood_group_cleansed","has_availability", "availability_eoy",
    'review_scores_accuracy','review_scores_checkin','review_scores_communication','review_scores_value',
    'price'

]

df_model = df_model.drop(columns=[c for c in cols_to_drop if c in df.columns])


# In[24]:


df_model.columns


# In[25]:


review_cols = [
    'review_scores_rating',
    'review_scores_cleanliness',
    'review_scores_location'
]
for col in review_cols:
    df_model[col] = pd.to_numeric(df_model[col], errors='coerce')


# In[26]:


for col in review_cols:
    df_model[f'{col}_missing'] = df_model[col].isna().astype(int)


# In[27]:


# only 25 rows host_since_missing is 0 ,price null ≈ host_since null ≈ listing incomplete
df_model = df_model[df_model['host_since_missing'] == 0].copy()


# In[28]:


df_model['instant_bookable'] = (
    df_model['instant_bookable']
    .map({'t': 1, 'f': 0})
    .astype('Int64')
)


# In[29]:


df_model['reviews_per_month'] = pd.to_numeric(
    df_model['reviews_per_month'],
    errors='coerce'
)
df_model['reviews_per_month_missing'] = (
    df_model['reviews_per_month'].isna().astype(int)
)


# In[30]:


df_model['reviews_per_month_filled'] = (
    df_model['reviews_per_month'].fillna(0)
)


# In[31]:


df_model['id'] = df_model['id'].astype(str)
df_model['host_id'] = df_model['host_id'].astype(str)


# In[32]:


df_model.drop(columns=['host_since_missing','reviews_per_month'],inplace=True)


# In[33]:


df_model.to_excel(r'C:\Users\1\Desktop\data_cleaned.xlsx',index=False)


# In[34]:


df_model.columns


# In[ ]:





# In[ ]:





create extension if not exists vector;

drop table if exists customers, products, orders, returns, refunds, tickets, policy_sections,
    audit_log, chats cascade;

create table customers (
    id text primary key,
    name text not null,
    address text not null
);

create table products (
    id text primary key,
    name text not null,
    category text not null,
    price int not null,
    returnable boolean not null,
    warranty_months int not null,
    description text not null
);

create table orders (
    id int primary key,
    customer_id text not null references customers,
    product_id text not null references products,
    amount int not null,
    payment text not null check (payment in ('prepaid', 'cod')),
    status text not null
        check (status in ('placed', 'packed', 'shipped', 'delivered', 'cancelled')),
    address text not null,
    ordered_on date not null,
    delivered_on date,
    check ((status = 'delivered') = (delivered_on is not null))
);

create table returns (
    id int generated always as identity primary key,
    order_id int not null unique references orders,
    reason text not null,
    status text not null check (status in ('requested', 'received'))
);

create table refunds (
    id int generated always as identity primary key,
    order_id int not null references orders,
    amount int not null check (amount > 0),
    reason text not null,
    status text not null check (status in ('pending', 'paid', 'rejected')),
    manager_note text,
    chat_id text
);

create table tickets (
    id int generated always as identity primary key,
    customer_id text not null references customers,
    summary text not null
);

create table policy_sections (
    policy text,
    section int,
    title text not null,
    body text not null,
    embedding vector(384) not null,
    words tsvector generated always as (to_tsvector('english', title || ' ' || body)) stored,
    primary key (policy, section)
);

create table audit_log (
    id int generated always as identity primary key,
    at timestamptz not null default now(),
    actor text not null,
    action text not null,
    order_id int,
    outcome text not null check (outcome in ('done', 'refused')),
    detail text
);

create table chats (
    id text primary key,
    customer_id text not null references customers,
    ended boolean not null default false
);
